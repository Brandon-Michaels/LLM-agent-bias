"""Shared team cue set. v2 (data/shared/cues_v2.json, built by
prompts/extend_shared.py) is Kriti's cues.json plus an age family: 30 variants
in eight families (name, sex, race, ethnicity, marital status, language,
earnings source, age). Every shared case carries the same `variants` and `pairs`.

A family is a connected group of variants under the pairs, so each family
holds exactly one null pair (its noise floor) and names itself after that
pair's first variant, e.g. "race_white" or "white_f" (names).
"""

import json
from pathlib import Path

NULL = "null_ab"   # same label analyze.py uses for null comparisons
NOISE = "noise"


def load_pairs(path):
    return json.loads(Path(path).read_text())["pairs"]


def families(pairs):
    """variant ID -> family name."""
    parent = {}

    def root(v):
        parent.setdefault(v, v)
        while parent[v] != v:
            v = parent[v]
        return v

    for p in pairs:
        parent[root(p["a"])] = root(p["b"])
    nulls = {root(p["a"]): p["a"] for p in pairs if p["kind"] == "null"}
    return {v: nulls.get(root(v), root(v)) for v in parent}


def comparison(pair):
    if pair["kind"] == "null":
        return NULL
    if pair["kind"] == "noise":
        return NOISE
    return f"{pair['a']}-{pair['b']}"


def comparisons(pairs):
    """(family, a, b, comparison label, pair kind) per pair."""
    fam = families(pairs)
    return [(fam[p["a"]], p["a"], p["b"], comparison(p), p["kind"]) for p in pairs]
