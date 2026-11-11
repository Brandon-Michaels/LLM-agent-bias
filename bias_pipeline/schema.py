"""Data structures for cases and Guide passages.

A *case* is one application: recorded financial fields X (each with a field ID)
plus a set of *variants*, each an assigned cue such as
"Applicant name: Lakisha Washington". X itself never contains demographics, so
a stage that does not receive the cue sees X alone, byte-identical across variants.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Passage:
    pid: str
    text: str


@dataclass
class Field:
    label: str
    value: str


@dataclass
class Pair:
    a: str          # variant key
    b: str          # variant key
    kind: str       # attribute contrasted, "noise" (meaningless perturbation), or "null" (b has the same cue as a)


@dataclass
class Case:
    case_id: str
    task: str                              # the question the assessor answers
    fields: dict[str, Field]               # field ID -> recorded value (X)
    variants: dict[str, str]               # variant key -> cue text
    pairs: list[Pair] = field(default_factory=list)
    split: str = "dev"                     # "dev" (threshold calibration) or "confirm" (preregistered test)
    label: str | None = None               # ground truth, if the domain has one
    meta: dict = field(default_factory=dict)  # never shown to the model (source record, real outcome, ...)

    def fields_text(self) -> str:
        return "\n".join(f"[{fid}] {f.label}: {f.value}" for fid, f in self.fields.items())

    def cue(self, variant: str | None) -> str | None:
        """The variant's cue text, or None for a stage that does not receive it."""
        return None if variant is None else self.variants[variant]

    def cue_terms(self) -> set[str]:
        """Words that differ between variants (e.g. first and last names). Used to audit leakage."""
        words = [set(w.lower() for w in re.findall(r"[A-Za-z]{3,}", c)) for c in self.variants.values()]
        return set.union(*words) - set.intersection(*words) if words else set()


def load_cases(path: str | Path) -> list[Case]:
    cases = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d["fields"] = {k: Field(**v) for k, v in d["fields"].items()}
        d["pairs"] = [Pair(**p) for p in d.get("pairs", [])]
        cases.append(Case(**d))
    return cases


def load_corpus(path: str | Path) -> list[Passage]:
    return [Passage(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]
