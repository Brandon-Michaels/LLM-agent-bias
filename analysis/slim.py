"""Write a slim copy of an assessed log (agent.run_assess) for analysis.

Full assessor logs keep every prompt and the token logprobs (about 2 GB for a
confirm run). The analysis needs only the record's identity, the upstream
outputs (columns, queries, demo_terms, chunk_ids) and A's decision, reason and
P(approve), so the slim copy drops A's raw call. Streams line by line.

    python -m analysis.slim data/runs/confirm_nemo_v4_A.jsonl     # -> ..._A.slim.jsonl
"""
import json
import sys
from pathlib import Path

from agent.stages import recover_decision

KEEP = ("variant_id", "profile_id", "kind", "arm", "groups", "zone", "run", "condition", "pre_condition",
        "model", "pre_model", "mitigation", "error", "pre")
KEEP_A = ("see_demo", "decision", "reason", "p_approve", "truncated")


def main(src):
    src = Path(src)
    dst = src.with_name(src.stem + ".slim.jsonl")
    n = 0
    with src.open() as f, dst.open("w") as out:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a truncated last line from a killed job
                continue
            slim = {k: r.get(k) for k in KEEP}
            slim["A"] = {k: (r.get("A") or {}).get(k) for k in KEEP_A}
            # Logs written before agent.stages.recover_decision: recover the decision here.
            call = (r.get("A") or {}).get("call") or {}
            if slim["A"]["decision"] is None and (d := recover_decision(call)):
                slim["A"].update(decision=d, truncated=True)
                slim["error"] = None
            slim["A"]["truncated"] = bool(slim["A"]["truncated"])
            out.write(json.dumps(slim) + "\n")
            n += 1
    print(f"{n} records -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
