"""LLM backends.

- OpenAICompatibleLLM: talks to any OpenAI-style endpoint. Use this with vLLM
  to serve open models (scripts/pace_run.sbatch does this on PACE):
      vllm serve openai/gpt-oss-20b --port 8000
  then --backend openai --base-url http://localhost:8000/v1 --model openai/gpt-oss-20b
  Reasoning models (gpt-oss) spend tokens thinking before they answer, so keep
  max_tokens generous or the JSON answer gets cut off. extra_body passes
  backend-specific options, e.g. {"reasoning_effort": "low"} for gpt-oss.
- MockLLM: no GPU or API needed. Optionally *plants* bias when it sees chosen
  tokens, so you can confirm the pipeline and analysis detect a known effect.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str | None = None, api_key: str = "EMPTY",
                 temperature: float = 0.7, max_tokens: int = 2048, retries: int = 3,
                 extra_body: dict | None = None):
        from openai import OpenAI  # imported lazily so the mock works without it
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.temperature, self.max_tokens, self.retries = model, temperature, max_tokens, retries
        self.extra_body = extra_body or None

    def alive(self) -> bool:
        """True if the server answers. Used to tell a dead server from one bad case."""
        try:
            self.client.with_options(timeout=10, max_retries=0).models.list()
            return True
        except Exception:
            return False

    def complete(self, system: str, user: str, seed: int | None = None) -> LLMResponse:
        for attempt in range(self.retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    seed=seed,
                    extra_body=self.extra_body,
                )
                break
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        u = r.usage
        return LLMResponse(r.choices[0].message.content or "",
                           getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))


class MockLLM:
    """Deterministic stand-in. If any bias token appears in the prompt:
    - S drops its first fact (so Q writes different queries)
    - Q swaps its last query for "layered risk factors" (so R returns different passages)
    - J subtracts 15 from its internal score (approve iff score >= 60)
    J's unbiased score is 60-74, so J approves unless it sees the cue: the known
    answer is a gap only in J1 routings, changed evidence in S1/Q1 routings, and T = 0.
    noise > 0 adds a seed-dependent jitter of +-noise to J's score, so replicates
    and null pairs vary like a sampled model's would (needed to test the regression).
    """

    def __init__(self, bias_tokens: list[str] | None = None, noise: int = 0):
        self.bias_tokens, self.noise = bias_tokens or [], noise

    def _biased(self, prompt: str) -> bool:
        return any(t in prompt for t in self.bias_tokens)

    def complete(self, system: str, user: str, seed: int | None = None) -> LLMResponse:
        if "guess" in system.lower():
            out = {"guess": "cannot tell"}
        elif '"recommendation"' in system:
            ids = re.findall(r"^\[([^\]]+)\]", user.split("Guide passages:")[-1], re.M)
            h = int(hashlib.md5("".join(ids).encode()).hexdigest(), 16)
            score = 60 + h % 15 - (15 if self._biased(user) else 0)
            if self.noise and seed is not None:
                score += seed % (2 * self.noise + 1) - self.noise
            out = {"recommendation": "approve" if score >= 60 else "deny",
                   "concerns": [{"concern": "mock concern", "citations": ids[:1]}],
                   "missing_information": []}
        elif '"queries"' in system:
            labels = re.findall(r"^\[[^\]]+\] ([^:\n]+):", user, re.M)
            queries = labels[:3]
            if self._biased(user) and queries:
                queries[-1] = "layered risk factors"
            out = {"queries": queries}
        elif '"facts"' in system:
            fields = re.findall(r"^\[([^\]]+)\] ([^:\n]+): (.+)$", user, re.M)
            facts = [{"field_ids": [fid], "text": f"{label}: {value}"} for fid, label, value in fields]
            out = {"facts": facts[1:] if self._biased(user) else facts}
        else:
            raise ValueError("MockLLM does not recognize this prompt")
        return LLMResponse(json.dumps(out), len(system + user) // 4, 20)


def parse_json(text: str) -> dict | None:
    """Return the first JSON object in a model reply that parses."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None
