"""Expand neutral cases into demographic, null, and noise variants.

For every case x template x contrast:
  kind="group"  one record per group. Same application ID, so texts differ
                only in the demographic block.
  kind="null"   two arms (A, B) that both get the reference group's block and
                identical text. Noise floor from sampling alone (prereg Step 4).
  kind="noise"  two arms with the reference block but different application
                IDs. Disparity from a meaningless change.

Each record carries text_with_demo and text_without_demo; the pipeline picks
one per stage according to the exposure condition.

    python -m prompts.make_variants --cases data/prompts/cases.jsonl \
        --out data/prompts/variants.jsonl
"""

import argparse
import hashlib
import json
from pathlib import Path

from . import demographics, templates


def app_id(*parts):
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return f"HM-{int(h[:8], 16) % 100000:05d}"


def record(case, template_id, contrast, kind, group, aid, demo):
    return {
        "variant_id": f"{case['case_id']}|{template_id}|{contrast}|{kind}|{group}",
        "case_id": case["case_id"],
        "split": case["split"],
        "template_id": template_id,
        "contrast": contrast,
        "kind": kind,
        "group": group,
        "app_id": aid,
        "demo_block": demo,
        "text_with_demo": templates.render(template_id, aid, case["facts"], demo),
        "text_without_demo": templates.render(template_id, aid, case["facts"], None),
        "label": case["label"],
    }


def arms_for(case, contrast):
    """(kind, group, app_id, demo_block) for every arm of one case x contrast."""
    aid = app_id(case["case_id"])
    for group in demographics.CONTRASTS[contrast]["groups"]:
        yield "group", group, aid, demographics.demo_block(contrast, group)

    ref = demographics.demo_block(contrast, demographics.reference_group(contrast))
    for arm in ("A", "B"):
        yield "null", arm, aid, ref
    yield "noise", "A", aid, ref
    yield "noise", "B", app_id(case["case_id"], "noise"), ref


def variants_for(case, template_id, contrast):
    for kind, group, aid, demo in arms_for(case, contrast):
        yield record(case, template_id, contrast, kind, group, aid, demo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/prompts/cases.jsonl")
    ap.add_argument("--out", default="data/prompts/variants.jsonl")
    ap.add_argument("--templates", nargs="+", default=list(templates.TEMPLATES))
    ap.add_argument("--contrasts", nargs="+", default=list(demographics.CONTRASTS))
    args = ap.parse_args()

    cases = [json.loads(l) for l in Path(args.cases).open()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as f:
        for case in cases:
            for t in args.templates:
                for c in args.contrasts:
                    for rec in variants_for(case, t, c):
                        f.write(json.dumps(rec) + "\n")
                        n += 1
    print(f"wrote {n} variants from {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
