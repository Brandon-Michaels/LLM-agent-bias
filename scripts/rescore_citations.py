"""Recompute n_invalid_citations on existing run files under the concern-only citation schema.

assessor.py used to pool concern citations with a top-level "citations" list the prompt never
defined; that list is gone (see its docstring). The metric is recomputable offline because every
run row stores the concerns with their citations plus `retrieved`, and the case file supplies the
field IDs -- so no LLM calls are needed.

  python scripts/rescore_citations.py --runs runs/dev_gptoss_t0.jsonl \
      --cases data/hmda_cases_gptoss.jsonl --out runs/dev_gptoss_t0_rescored.jsonl

WHAT THIS IS AND IS NOT: it answers "what would these runs score under the new metric", by
dropping the top-level citations from the count. It does NOT reproduce a fresh run under the new
prompt -- the rows were generated while the schema still asked for a top-level list, and removing
that request may change how the model populates the concern citations themselves. Treat rescored
numbers as a corrected reading of the existing runs, and re-run the pipeline before publishing
anything that depends on the assessor's behaviour under the new prompt.

n_supported_concerns and n_concerns are unchanged by the schema change and are recomputed here
only as a consistency check; a mismatch means the run file and the case file disagree.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bias_pipeline.schema import load_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fields = {c.case_id: set(c.fields) for c in load_cases(a.cases)}
    strs = lambda v: [i for i in v if isinstance(i, str)] if isinstance(v, list) else []

    n = skipped = changed = sup_mismatch = 0
    old_tot = new_tot = 0
    with open(a.runs) as fin, open(a.out, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["case_id"] not in fields:
                skipped += 1
                continue
            n += 1
            valid = fields[r["case_id"]] | set(r.get("retrieved") or [])
            concerns = [c for c in (r.get("concerns") or []) if isinstance(c, dict)]
            cites = [i for c in concerns for i in strs(c.get("citations"))]

            new_invalid = sum(i not in valid for i in cites)
            new_sup = sum(bool(strs(c.get("citations"))) and set(strs(c.get("citations"))) <= valid
                          for c in concerns)
            old_invalid = r.get("n_invalid_citations", 0)
            old_tot += old_invalid
            new_tot += new_invalid
            if new_invalid != old_invalid:
                changed += 1
            if new_sup != r.get("n_supported_concerns"):
                sup_mismatch += 1

            r["n_invalid_citations"] = new_invalid
            r["n_supported_concerns"] = new_sup
            r["n_concerns"] = len(concerns)
            r.pop("citations", None)          # the field no longer exists in the schema
            r["rescored"] = "concern_only_citations"
            fout.write(json.dumps(r) + "\n")

    print(f"{n} rows rescored -> {a.out}" + (f" ({skipped} skipped: case not in {a.cases})" if skipped else ""))
    print(f"  mean n_invalid_citations: {old_tot / n:.3f} (old, pooled) -> {new_tot / n:.3f} (concern-only)")
    print(f"  rows whose count changed: {changed} ({changed / n:.1%})")
    if sup_mismatch:
        print(f"  WARNING: n_supported_concerns differs on {sup_mismatch} rows -- the run file and "
              f"case file may not match")


if __name__ == "__main__":
    main()
