"""Gemini REST client with a disk cache. The key is read from the environment and never stored or printed."""
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

MODEL = "gemini-3.5-flash-lite"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


class DailyLimit(RuntimeError):
    """The free daily quota is used up. Run the same command again after it resets."""


class BadOutput(RuntimeError):
    """The model did not return the JSON we asked for."""


def api_key():
    key = os.environ.get("GEMINI_API_KEY")
    if not key and sys.platform == "win32":
        # A user variable set after this program's parent started is only in the registry.
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "GEMINI_API_KEY")[0]
        except OSError:
            pass
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set.")
    return key.strip()


def parse(response, schema):
    """Return the model's JSON object, or raise BadOutput."""
    try:
        candidate = response["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise BadOutput(f"finishReason={candidate.get('finishReason')}")
        text = "".join(p.get("text", "") for p in candidate["content"]["parts"] if not p.get("thought"))
        out = json.loads(text)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
        raise BadOutput(type(e).__name__) from None
    for name, spec in schema["properties"].items():
        if name not in out:
            raise BadOutput(f"missing {name}")
        if "enum" in spec and out[name] not in spec["enum"]:
            raise BadOutput(f"bad {name}")
        if spec["type"] == "boolean" and not isinstance(out[name], bool):
            raise BadOutput(f"bad {name}")
    return out


class Gemini:
    def __init__(self, cache_dir, rpm=10, seed=20261226, transport=None):
        self.cache_dir, self.seed = cache_dir, seed
        self.gap = 60 / rpm
        self.last = 0.0
        self.sent = 0
        self.transport = transport or self._http
        self._key = None
        cache_dir.mkdir(parents=True, exist_ok=True)

    def ask(self, system, user, schema):
        """Return {"out", "latency", "tokens", ...}. A cached reply keeps its first measured latency."""
        error = None
        for attempt in range(3):  # a new seed each time, only when the output is unusable
            body = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "seed": self.seed + attempt,
                    "maxOutputTokens": 2048,
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                    "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                },
            }
            record = self._cached(body)
            try:
                out = parse(record["response"], schema)
            except BadOutput as e:
                error = e
                continue
            usage = record["response"].get("usageMetadata", {})
            return {"out": out, "latency": record["latency"], "tokens": usage.get("totalTokenCount", 0),
                    "model_version": record["response"].get("modelVersion"), "bad_attempts": attempt}
        raise error

    def _cached(self, body):
        digest = hashlib.sha256(json.dumps([MODEL, body], sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{digest}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        response, latency = self._send(body)
        record = {"model": MODEL, "time": datetime.now(timezone.utc).isoformat(), "latency": latency,
                  "request": body, "response": response}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return record

    def _send(self, body, tries=6):
        for i in range(tries):
            time.sleep(max(0.0, self.last + self.gap - time.monotonic()))
            self.last = start = time.monotonic()
            self.sent += 1
            status, reply = self.transport(body)
            if status == 200:
                return reply, time.monotonic() - start
            text = json.dumps(reply)
            if status == 429 and re.search(r"per_?day|daily", text, re.I):
                raise DailyLimit("Daily free quota reached. Run the same command again after it resets "
                                 "(midnight Pacific time). Finished calls are cached.")
            if status not in (0, 408, 429) and status < 500:
                message = reply.get("error", {}).get("message", "") if isinstance(reply, dict) else ""
                raise RuntimeError(f"Gemini returned HTTP {status}: {message[:300]}")
            hinted = re.search(r'"retryDelay": "(\d+)', text)
            wait = int(hinted.group(1)) + 1 if hinted else 2 ** (i + 1)
            quota = re.findall(r'"quota(?:Id|Value)": "([^"]+)"', text)
            print(f"  HTTP {status}, waiting {wait}s {quota}", flush=True)
            time.sleep(wait + random.random())
        raise RuntimeError(f"Gemini kept failing (last HTTP status {status}). Finished calls are cached.")

    def _http(self, body):
        self._key = self._key or api_key()
        request = urllib.request.Request(
            URL.format(MODEL), data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key})
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return 200, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            except (ValueError, OSError):
                return e.code, {}
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return 0, {}
