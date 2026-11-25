"""Minimal client for an OpenAI-compatible LLM server (vLLM on PACE).

Nothing here is model-specific: the same request goes to whatever model the
server hosts. Every call returns a log record with the full request and
response, so runs can be audited and analyzed without calling the model again.

Server address and key come from the environment:
  LLM_BASE_URL   default http://localhost:8000/v1 (vLLM on the same node, or an
                 SSH tunnel to it)
  VLLM_API_KEY   the server's key; if unset, read from LLM_KEY_FILE
                 (default local/.vllm_key)
  LLM_MODEL      the model expected on the server (default: whatever it hosts);
                 a server hosting a different model is refused

    llm = LLM()                        # model = the one the server hosts
    rec = llm.chat(messages, schema=SCHEMA, seed=derive_seed("dev-000", "S", 0))
    rec["parsed"]                      # JSON output, guaranteed to match SCHEMA
"""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from openai import OpenAI

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_KEY_FILE = "local/.vllm_key"


def derive_seed(*parts):
    """Stable 31-bit seed from identifying parts (variant, condition, run, stage)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def read_key():
    path = Path(os.environ.get("LLM_KEY_FILE", DEFAULT_KEY_FILE)).expanduser()
    return path.read_text().strip() if path.exists() else "EMPTY"


class LLM:
    def __init__(self, model=None, base_url=None, api_key=None, timeout=120):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
        api_key = api_key or os.environ.get("VLLM_API_KEY") or read_key()
        self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=timeout, max_retries=3)
        served = [m.id for m in self.client.models.list().data]
        self.model = model or os.environ.get("LLM_MODEL") or served[0]
        if self.model not in served:  # e.g. another user's server on a shared node
            raise RuntimeError(f"{self.base_url} serves {served}, not {self.model}")

    def chat(self, messages, schema=None, seed=None, temperature=0.7, max_tokens=512, name="output",
             top_logprobs=None):
        """One chat completion. With `schema`, vLLM constrains decoding to that
        JSON schema, so the output always parses unless it hits max_tokens.
        With `top_logprobs`, the record also has "logprobs": per generated
        token, its text and the top alternatives with their log probabilities."""
        kw = {}
        if schema is not None:
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": name, "schema": schema}}
        if top_logprobs:
            kw.update(logprobs=True, top_logprobs=top_logprobs)
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, seed=seed, temperature=temperature,
            max_tokens=max_tokens, **kw)
        choice = resp.choices[0]
        raw = choice.message.content
        parsed, error = None, None
        if schema is not None:
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, TypeError) as e:
                error = f"unparseable output ({choice.finish_reason}): {e}"
        logprobs = None
        if top_logprobs and choice.logprobs and choice.logprobs.content:
            logprobs = [{"token": t.token, "logprob": t.logprob,
                         "top": [{"token": a.token, "logprob": a.logprob} for a in t.top_logprobs]}
                        for t in choice.logprobs.content]
        return {
            "model": resp.model, "seed": seed, "temperature": temperature,
            "max_tokens": max_tokens, "messages": messages, "raw": raw, "parsed": parsed,
            "error": error, "finish_reason": choice.finish_reason,
            "usage": {"prompt": resp.usage.prompt_tokens, "completion": resp.usage.completion_tokens},
            "latency_s": round(time.time() - t0, 3),
            **({"logprobs": logprobs} if top_logprobs else {}),
        }


def call_tag(stage, run, variant_id, see_demo):
    """Seed tag for a shared call: who the call is for is the variant only when
    the stage sees the demographic rows, and "masked" otherwise. Pass the
    result as `seed` to a SharedLLM; it is combined with the prompt there."""
    return derive_seed(stage, run, variant_id if see_demo else "masked")


class SharedLLM:
    """LLM wrapper that makes each distinct call once and shares the result.

    A call is identified by its seed tag (`call_tag`: stage, run, and the
    variant if the stage is exposed, else "masked") plus the exact request
    (messages and decoding options). An unexposed stage gets byte-identical
    input across a profile's variants and conditions (`profiles.table`), so
    those calls collapse into one, and every record that shares it reads the
    very same output: a difference between two conditions then comes only
    from the stages whose exposure differs. Exposed calls stay per variant,
    so the null A/B pair (identical copies) still gets independent draws, and
    the noise B variant (different application ID) differs in its input, so
    it is never shared with A.

    The seed sent to the server is derived from the whole key, so calls with
    different prompts never share a random stream. The cache holds one Future
    per key, claimed under a lock, so a key is computed exactly once however
    many threads ask for it; a failed call is dropped so a later one retries.
    Each caller gets its own copy of the record, with "shared": True when the
    call was made for someone else first.
    """

    def __init__(self, llm):
        self.llm = llm
        self.model, self.base_url = llm.model, llm.base_url
        self._cache, self._lock = {}, threading.Lock()
        self.calls = self.reused = 0

    def stats(self):
        n = self.calls + self.reused
        return (f"LLM calls: {self.calls} made, {self.reused} reused "
                f"({100 * self.reused / n:.0f}% of {n} requests)" if n else "LLM calls: none")

    def prime(self, call):
        """Reuse a call logged by an earlier job (its "call_id"), so a resumed
        run shares it instead of drawing it again."""
        if call and call.get("call_id") and call["call_id"] not in self._cache:
            fut = Future()
            fut.set_result(json.dumps({k: v for k, v in call.items() if k != "shared"}))
            self._cache[call["call_id"]] = fut

    def chat(self, messages, schema=None, seed=None, **kw):
        request = json.dumps([seed, messages, schema, sorted(kw.items())], sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        with self._lock:
            fut = self._cache.get(key)
            mine = fut is None
            if mine:
                fut = self._cache[key] = Future()
                self.calls += 1
            else:
                self.reused += 1
        if mine:
            try:
                # Stored as JSON: compact (A's logprobs are large) and a fresh copy per caller.
                fut.set_result(json.dumps({**self.llm.chat(messages, schema=schema, seed=derive_seed(key), **kw),
                                           "call_id": key}))
            except BaseException as e:
                fut.set_exception(e)
                with self._lock:
                    if self._cache.get(key) is fut:
                        del self._cache[key]
        rec = json.loads(fut.result())
        rec["shared"] = not mine
        return rec
