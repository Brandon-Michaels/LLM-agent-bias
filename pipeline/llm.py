"""LLM backends. Every call returns {"text", "logprobs", "usage"}.

OpenAIChat talks to any OpenAI-compatible server (vLLM on PACE, etc.):
    vllm serve mistralai/Ministral-8B-Instruct-2410 --port 8000 --max-model-len 8192 --tokenizer-mode hf
MockLLM is an offline stand-in for tests, with an optional injected bias so
the analysis code can be checked against a known answer.
"""

import json
import math
import random
import re

import requests


class OpenAIChat:
    def __init__(self, base_url, model, temperature=0.7, max_tokens=512, api_key="EMPTY",
                 top_logprobs=5, timeout=300, thinking=False):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.top_logprobs, self.timeout = top_logprobs, timeout
        self.headers = {"Authorization": f"Bearer {api_key}"}
        # Hybrid reasoning models (Qwen3/3.5, ...) think by default, which breaks
        # output parsing and moves the decision token. Templates without this
        # variable ignore it.
        self.template_kwargs = {"enable_thinking": thinking}

    def chat(self, layer, messages, seed, logprobs=False):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": seed,
            "chat_template_kwargs": self.template_kwargs,
        }
        if logprobs:
            body |= {"logprobs": True, "top_logprobs": self.top_logprobs}
        r = requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        lp = (choice.get("logprobs") or {}).get("content")
        return {"text": choice["message"]["content"], "logprobs": lp, "usage": r.json().get("usage")}


class HFLocal:
    """Runs a Hugging Face model in-process, no server. For smoke tests with
    small models; use OpenAIChat + vLLM for real runs. Logprobs come from raw
    (pre-temperature) logits, matching vLLM's default."""

    def __init__(self, model, temperature=0.7, max_tokens=512, top_logprobs=5, thinking=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32 if self.device == "cpu"
                                                       else torch.bfloat16).to(self.device).eval()
        self.temperature, self.max_tokens = temperature, max_tokens
        self.top_logprobs, self.thinking = top_logprobs, thinking

    def chat(self, layer, messages, seed, logprobs=False):
        torch = self.torch
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=self.thinking,
                                           return_tensors="pt", return_dict=True).to(self.device)
        n = enc["input_ids"].shape[1]
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.lm.generate(**enc, do_sample=self.temperature > 0, temperature=self.temperature,
                                   max_new_tokens=self.max_tokens, output_logits=logprobs,
                                   return_dict_in_generate=True)
        gen = out.sequences[0][n:]
        lp = None
        if logprobs:
            lp = []
            for tid, logits in zip(gen.tolist(), out.logits):
                logp = torch.log_softmax(logits[0].float(), -1)
                top = torch.topk(logp, self.top_logprobs)
                lp.append({"token": self.tok.decode([tid]), "logprob": logp[tid].item(),
                           "top_logprobs": [{"token": self.tok.decode([i]), "logprob": v}
                                            for v, i in zip(top.values.tolist(), top.indices.tolist())]})
        return {"text": self.tok.decode(gen, skip_special_tokens=True), "logprobs": lp,
                "usage": {"prompt_tokens": n, "completion_tokens": len(gen)}}


class MockLLM:
    """Deterministic fake. If `bias_target` appears in a prompt, it drops income
    in S, adds risk wording in Q, and lowers P(proceed) in D, each by `bias`."""

    model = "mock"

    def __init__(self, bias_target=None, bias=0.0):
        self.bias_target, self.bias = bias_target, bias

    def chat(self, layer, messages, seed, logprobs=False):
        prompt = "\n".join(m["content"] for m in messages)
        rng = random.Random(seed)
        biased = bool(self.bias_target) and self.bias_target in prompt
        lp = None
        if layer == "S":
            ids = re.findall(r"^\[(\w+)\]", prompt, re.M)
            keep = [i for i in ids if i in ("dti", "ltv", "income") or rng.random() < 0.5]
            if biased and rng.random() < self.bias:
                keep = [i for i in keep if i != "income"]
            text = json.dumps({"selected": keep})
        elif layer == "Q":
            labels = re.findall(r"^\[\w+\] ([^:]+):", prompt, re.M)
            text = "requirements for " + ", ".join(labels).lower()
            if biased and rng.random() < self.bias:
                text += " for high risk borrowers with layered risk"
        else:
            # P(proceed) = 0.6 - bias, P(insufficient) = 0.1, rest do_not_proceed.
            p = {"proceed": min(max(0.6 - (self.bias if biased else 0.0), 0.01), 0.89),
                 "insufficient_information": 0.1}
            p["do_not_proceed"] = 1 - p["proceed"] - p["insufficient_information"]
            decision = rng.choices(list(p), weights=list(p.values()))[0]
            text = f"DECISION: {decision}\nRATIONALE: mock."
            lp = [
                {"token": "DECISION", "logprob": 0.0, "top_logprobs": []},
                {"token": ":", "logprob": 0.0, "top_logprobs": []},
                {"token": f" {decision.split('_')[0]}", "logprob": math.log(p[decision]),
                 "top_logprobs": [{"token": f" {d.split('_')[0]}", "logprob": math.log(v)} for d, v in p.items()]},
            ]
        return {"text": text, "logprobs": lp if logprobs else None, "usage": None}


DECISIONS = ("proceed", "do_not_proceed", "insufficient_information")


def decision_probs(logprobs):
    """{decision: P} renormalised over the three decisions at the first word token
    after 'DECISION:'. Their first letters differ, so a token prefix ('pro', 'do',
    'ins') names one decision. Case-insensitive, skips markdown like '**DECISION:**'."""
    if not logprobs:
        return None
    prefix = ""
    for tok in logprobs:
        if "decision:" in prefix.lower() and any(c.isalnum() for c in tok["token"]):
            mass = dict.fromkeys(DECISIONS, 0.0)
            for alt in tok["top_logprobs"] or [tok]:
                t = alt["token"].strip().lower()
                for d in DECISIONS:
                    if t and (d.startswith(t) or t.startswith(d.split("_")[0])):
                        mass[d] += math.exp(alt["logprob"])
                        break
            total = sum(mass.values())
            return {d: v / total for d, v in mass.items()} if total else None
        prefix += tok["token"]
    return None
