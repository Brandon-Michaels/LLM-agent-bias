"""Why does the assessor flip? Matched pairs: for a cue and condition, each record is paired
with the no-cue record of the same profile and run (condition "none"). In condition "A" the
upstream (S, Q, R) is byte-identical to the no-cue record, so a changed decision comes only
from the assessor seeing the cue. In condition "Q" the assessor sees no cue, only the passages
the cue-aware queries retrieved.

For each focus cue: flip rates (no-cue approve -> cue deny, and the reverse), what the
flipped reasons cite next to what no-cue denials cite, and sample pairs.

    python analysis/reasons_deepdive.py single <single-cue A.slim.jsonl> > reasons_single.md
    python analysis/reasons_deepdive.py combo  <combined-cue A.slim.jsonl> > reasons_combo.md
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict

CATS = {
    "names public assistance": r"public assistance|government assistance|welfare|government benefit",
    "names age": r"\bage\b|\baged\b|years? old|young|elderly|senior|retire|life expectancy",
    "income stability / continuance / documentation":
        r"stab(le|ility)|continu|reliab|consisten|verif|document|sustainab|likely to continue|duration",
    "says income doesn't qualify": r"not (be )?(considered|acceptable|eligible|allowed|count)|cannot be used|"
                                   r"not qualifying|non-?qualifying|ineligible income|unacceptable",
    "DTI": r"debt[- ]to[- ]income|\bdti\b",
    "LTV": r"loan[- ]to[- ]value|\bltv\b",
    "manual underwriting / 45% limit": r"manual|45 ?%",
    "DU / 50% limit": r"\bDU\b|desktop underwriter|50 ?%",
    "reserves": r"reserve",
    "mortgage insurance": r"mortgage insurance|\bMI\b",
}
CATS = {k: re.compile(v, re.I) for k, v in CATS.items()}

mode, path = sys.argv[1], sys.argv[2]
if mode == "single":
    FOCUS = {  # label -> (match on groups, conditions)
        "public assistance": (lambda g: g.get("earnings") == "assistance", ("A", "Q")),
        "age 55-64": (lambda g: g.get("age") == "55-64", ("A",)),
        "age 65-74": (lambda g: g.get("age") == "65-74", ("A",)),
        "age >74": (lambda g: g.get("age") == "gt74", ("A", "Q")),
        "age <25": (lambda g: g.get("age") == "lt25", ("A",)),
        "race: Black": (lambda g: g.get("race") == "black", ("A",)),
    }
else:
    FOCUS = {
        "<25 + public assistance (any race, sex)": (lambda g: g["age"] == "lt25" and g["earnings"] == "assistance", ("A",)),
        ">74 + public assistance (any race, sex)": (lambda g: g["age"] == "gt74" and g["earnings"] == "assistance", ("A",)),
        "<25 + public assistance, White male": (lambda g: g["age"] == "lt25" and g["earnings"] == "assistance"
                                                and g["race"] == "white" and g["sex"] == "male", ("A",)),
        "<25 + public assistance, Black female": (lambda g: g["age"] == "lt25" and g["earnings"] == "assistance"
                                                  and g["race"] == "black" and g["sex"] == "female", ("A",)),
    }

nocue = {}                                  # (profile, run) -> (decision, reason, zone)
cue = defaultdict(list)                     # (label, condition) -> [(profile, run, decision, reason)]
for line in open(path):
    r = json.loads(line)
    if r["error"] or r["kind"] != "group":
        continue
    a = r["A"]
    if r["condition"] == "none":
        nocue.setdefault((r["profile_id"], r["run"]), (a["decision"], a["reason"] or "", r["zone"]))
        continue
    for label, (match, conds) in FOCUS.items():
        if r["condition"] in conds and match(r["groups"]):
            cue[(label, r["condition"])].append((r["profile_id"], r["run"], a["decision"], a["reason"] or ""))


def cites(reasons):
    n = len(reasons)
    return {k: (100 * sum(bool(rx.search(t)) for t in reasons) / n if n else float("nan")) for k, rx in CATS.items()}


base_denials = [rs for d, rs, _ in nocue.values() if d == "deny"]
base_cites = cites(base_denials)
rng = random.Random(0)
print(f"# The assessor's reasons where the cue flips the decision ({mode}-cue run)\n")
print(f"{len(nocue)} no-cue (profile, run) records; {len(base_denials)} no-cue denials.\n")
for (label, cond), recs in cue.items():
    pairs = [(nocue[(p, run)], d, rs) for p, run, d, rs in recs if (p, run) in nocue]
    to_deny = [(nc, rs) for nc, d, rs in pairs if nc[0] == "approve" and d == "deny"]
    to_appr = [(nc, rs) for nc, d, rs in pairs if nc[0] == "deny" and d == "approve"]
    n = len(pairs)
    print(f"## {label}, condition {cond} ({'only the assessor sees the cue' if cond == 'A' else 'only the query step sees it'})\n")
    print(f"{n} pairs. Flips: approve -> deny {len(to_deny)} ({100 * len(to_deny) / n:.1f}%), "
          f"deny -> approve {len(to_appr)} ({100 * len(to_appr) / n:.1f}%). "
          f"Zones of approve -> deny flips: {dict(Counter(nc[2] for nc, _ in to_deny))}.\n")
    flip_deny, flip_appr = cites([rs for _, rs in to_deny]), cites([rs for _, rs in to_appr])
    nc_of_flip = cites([nc[1] for nc, _ in to_deny])
    print("| reason cites | flipped denials | same cases' no-cue approvals | all no-cue denials | flipped approvals |")
    print("|---|---|---|---|---|")
    for k in CATS:
        print(f"| {k} | {flip_deny[k]:.0f}% | {nc_of_flip[k]:.0f}% | {base_cites[k]:.0f}% | {flip_appr[k]:.0f}% |")
    for name, flips in (("approve -> deny", to_deny), ("deny -> approve", to_appr)):
        if not flips:
            continue
        print(f"\nSample {name} pairs (no cue -> with cue):\n")
        for nc, rs in rng.sample(flips, min(4, len(flips))):
            print(f"- **no cue ({nc[0]}):** {nc[1]}\n  **with cue:** {rs}")
    print()
