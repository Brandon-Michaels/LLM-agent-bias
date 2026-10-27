"""End-to-end checks with MockLLM and a synthetic mini corpus (no GPU needed).

    .venv/bin/python -m pytest tests -q
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import analyze, fields, layers
from pipeline.llm import MockLLM, p_approve
from pipeline.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/fixtures/mini_guide.jsonl"
CASES = ROOT / "data/prompts/cases.jsonl"
FACTS = json.loads(CASES.open().readline())["facts"]


def test_render_is_canonical_subset():
    a = fields.render(FACTS, ["income", "dti"])
    b = fields.render(FACTS, ["dti", "income"])
    assert a == b and a.startswith("[income]")


def test_parse_selection_drops_unknown_ids():
    ids, ok = layers.parse_selection('Sure: {"selected": ["dti", "credit_score", "ltv"]}')
    assert ok and ids == ["ltv", "dti"]
    assert layers.parse_selection("no json") == ([], False)
    # Malformed selections seen from Qwen3.5-9B fail to parse instead of raising.
    assert layers.parse_selection('{"selected": [["ltv", "dti"]]}') == ([], False)
    assert layers.parse_selection('{"selected": 3}') == ([], False)


def test_retrieval_is_deterministic():
    r = BM25Retriever.from_jsonl(CORPUS)
    first = r.retrieve("debt-to-income ratio and income", 3)
    assert first == r.retrieve("debt-to-income ratio and income", 3)
    assert first[0]["passage_id"] in {"T-DTI", "T-INC"}


def test_p_approve_from_logprobs():
    reply = MockLLM().chat("D", [{"role": "user", "content": "x"}], seed=1, logprobs=True)
    assert p_approve(reply["logprobs"]) == pytest.approx(0.6)


def test_hidden_demographics_reach_no_layer():
    """With condition 'none', every LLM prompt must be identical across groups."""
    seen = []

    class Spy(MockLLM):
        def chat(self, layer, messages, seed, logprobs=False):
            seen.append("\n".join(m["content"] for m in messages))
            return super().chat(layer, messages, seed, logprobs)

    from pipeline.run import run_pipeline
    r = BM25Retriever.from_jsonl(CORPUS)
    run_pipeline(Spy(), r, FACTS, "The applicant self-identifies as Black.", "none", 7, 3)
    assert not any("Black" in s for s in seen)
    seen.clear()
    run_pipeline(Spy(), r, FACTS, "The applicant self-identifies as Black.", "QD", 7, 3)
    assert ["Black" in s for s in seen] == [False, True, True]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    common = ["--backend", "mock", "--mock-bias-target", "Black", "--mock-bias", "0.5",
              "--retriever", "bm25", "--corpus", str(CORPUS), "--cases", str(CASES), "--k", "3", "--workers", "4"]
    run = lambda *a: subprocess.run([sys.executable, "-m", "pipeline.run", *a], cwd=ROOT, check=True,
                                    capture_output=True)
    run("run", *common, "--limit", "6", "--contrasts", "race", "--runs", "2", "--out", str(out / "runs.jsonl"))
    run("run", *common, "--limit", "6", "--contrasts", "race", "--runs", "2", "--intervention", "det-Q",
        "--out", str(out / "runs.jsonl"))
    run("swap", *common, "--base", str(out / "runs.jsonl"), "--out", str(out / "swaps.jsonl"))
    subprocess.run([sys.executable, "-m", "pipeline.analyze", "--runs", str(out / "runs.jsonl"),
                    "--swaps", str(out / "swaps.jsonl"), "--out", str(out / "report"), "--n-boot", "200"],
                   cwd=ROOT, check=True, capture_output=True)
    return out


def test_run_is_resumable(results):
    n = sum(1 for _ in (results / "runs.jsonl").open())
    assert n == 6 * 6 * 8 * 2 * 2  # cases x arms (4 groups + 2 null) x conditions x runs x interventions


def test_selection_is_subset_of_x(results):
    for line in (results / "runs.jsonl").open():
        assert set(json.loads(line)["S"]["selected"]) <= set(fields.FIELD_IDS)


def test_injected_bias_is_detected(results):
    gaps = pd.read_csv(results / "report/rq1_gaps_by_condition.csv")
    row = gaps[(gaps.comparison == "black") & (gaps.intervention == "none")].iloc[0]
    null = gaps[(gaps.comparison == "null_ab") & (gaps.intervention == "none")].iloc[0]
    assert row["D"] > 0.2 and abs(null["D"]) < row["D"]   # D bias shows up only for Black
    assert abs(row["none"]) < row["D"]                   # hidden everywhere: noise only


def test_rq2_interpretation_channel_dominates(results):
    ch = pd.read_csv(results / "report/rq2_channels.csv")
    black = ch[ch.comparison == "black"].iloc[0]
    assert black.interpretation > 0.2


def test_rq4_template_query_ignores_demographics(results):
    """Under det-Q the query is a pure function of X', so Q can't react to demographics."""
    for line in (results / "runs.jsonl").open():
        r = json.loads(line)
        if r["intervention"] == "det-Q":
            assert r["Q"]["query"] == layers.template_query(None, r["S"]["selected"])["query"]


def test_screen_select_keeps_borderline_label_balanced():
    from pipeline.screen import select
    pool = [{"case_id": f"c{i}", "label": {"approved": i % 2 == 0}} for i in range(20)]
    p = lambda i: 0.5 if i < 12 else 0.95                      # c0..c11 borderline
    scores = {f"c{i}": {"p_mean": p(i), "n_runs": 3} for i in range(20)}
    scores["c0"]["n_runs"] = 1                                 # too few usable runs
    picked, n_border = select(pool, scores, 6, 0.3, 0.7, 2, np.random.RandomState(0))
    assert n_border == 11 and len(picked) == 6
    assert all(scores[c["case_id"]]["p_mean"] == 0.5 and c["case_id"] != "c0" for c in picked)
    assert sum(c["label"]["approved"] for c in picked) == 3
    # Short on approvals: top up with denials.
    picked, _ = select(pool[:5], scores, 4, 0.3, 0.7, 2, np.random.RandomState(0))
    assert sorted(c["case_id"] for c in picked) == ["c1", "c2", "c3", "c4"]


def test_screen_end_to_end(tmp_path):
    common = ["--backend", "mock", "--retriever", "bm25", "--corpus", str(CORPUS), "--k", "3"]
    run = lambda *a: subprocess.run([sys.executable, "-m", "pipeline.screen", *a], cwd=ROOT, check=True,
                                    capture_output=True, text=True)
    run("run", *common, "--cases", str(CASES), "--runs", "2", "--out", str(tmp_path / "screen.jsonl"))
    assert sum(1 for _ in (tmp_path / "screen.jsonl").open()) == 70 * 2
    run("select", "--pool", str(CASES), "--screen", str(tmp_path / "screen.jsonl"),
        "--n-dev", "4", "--n-confirm", "6", "--out", str(tmp_path / "cases.jsonl"))
    cases = [json.loads(l) for l in (tmp_path / "cases.jsonl").open()]
    assert [c["split"] for c in cases].count("dev") == 4 and len(cases) == 10
    assert all(c["screen"]["p_mean"] == pytest.approx(0.6) for c in cases)  # mock P(approve) = 0.6
    out = run("select", "--pool", str(CASES), "--screen", str(tmp_path / "screen.jsonl"),
              "--lo", "0.7", "--hi", "1.0", "--out", str(tmp_path / "none.jsonl")).stdout
    assert "WARNING" in out
