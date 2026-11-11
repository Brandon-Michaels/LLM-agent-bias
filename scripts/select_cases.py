"""Pick cases whose all-hidden approval rate is mid-range, and split them into dev / confirm.

Cases the model always approves or always denies leave no room for a cue to
move the decision, and they make stage effects saturate (see analyze.py). This
keeps cases whose S0Q0J0 approval rate, from a --masked-only pilot, lies in
[lo, hi], then randomly assigns n_dev to "dev" and n_confirm to "confirm".
The pilot never shows a cue, so selection uses no demographic outcome.

  python run_experiment.py --backend openai ... --cases data/hmda_pool.jsonl \
      --masked-only --replicates 5 --out runs/pilot_gptoss.jsonl
  python scripts/select_cases.py --pilot runs/pilot_*.jsonl     # -> data/hmda_cases.jsonl

With several pilot files (one per model) the rate is averaged over models.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/hmda_pool.jsonl")
    ap.add_argument("--pilot", nargs="+", required=True)
    ap.add_argument("--lo", type=float, default=0.2)
    ap.add_argument("--hi", type=float, default=0.8)
    ap.add_argument("--n-dev", type=int, default=20)
    ap.add_argument("--n-confirm", type=int, default=50)
    ap.add_argument("--positive", default="approve")
    ap.add_argument("--stratify", action="store_true",
                    help="draw cases evenly across the distinct approval rates instead of uniformly at "
                         "random, round-robin over the rates. Because the draw interleaves rates, the "
                         "dev and confirm splits end up matched on difficulty too.")
    ap.add_argument("--require-all-models", action="store_true",
                    help="keep a case only if EVERY model's rate is in [lo, hi], not just the average. "
                         "Averaging can keep a case that one model always approves and another always "
                         "denies, where no cue can move that model's decision.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/hmda_cases.jsonl")
    a = ap.parse_args()

    ys = defaultdict(list)  # (case, model) -> 0/1 decisions
    for p in a.pilot:
        for l in open(p):
            r = json.loads(l)
            if r["routing"] == "S0Q0J0" and r["recommendation"] is not None:
                ys[(r["case_id"], r["model"])].append(int(r["recommendation"] == a.positive))
    by_case = defaultdict(list)
    for (cid, _), v in ys.items():
        by_case[cid].append(sum(v) / len(v))
    rate = {cid: sum(v) / len(v) for cid, v in by_case.items()}

    per_model = {cid: sorted(v) for cid, v in by_case.items()}  # every model's own rate, for the meta
    in_band = lambda cid: (all(a.lo <= r <= a.hi for r in by_case[cid]) if a.require_all_models
                           else a.lo <= rate[cid] <= a.hi)

    pool = [json.loads(l) for l in open(a.pool) if l.strip()]
    eligible = [c for c in pool if c["case_id"] in rate and in_band(c["case_id"])]
    rng = random.Random(a.seed)
    rng.shuffle(eligible)
    want = a.n_dev + a.n_confirm

    if a.stratify:
        # Group by the case's own approval rate, then take one from each rate in turn. A rate that
        # runs out is skipped, so its shortfall is absorbed by the others rather than shrinking the
        # sample. The interleaved order is kept: the dev/confirm cut below then inherits the
        # stratification instead of taking 20 cases that might all sit in one band.
        bands = defaultdict(list)
        for c in eligible:
            bands[round(rate[c["case_id"]], 3)].append(c)
        order = sorted(bands)
        interleaved, i = [], 0
        while len(interleaved) < want and any(bands[b] for b in order):
            b = order[i % len(order)]
            if bands[b]:
                interleaved.append(bands[b].pop())
            i += 1
        print("stratified over rates " + ", ".join(f"{b}: {len(bands[b]) + sum(1 for c in interleaved if round(rate[c['case_id']], 3) == b)}" for b in order))
        eligible = interleaved
    if len(eligible) < want:
        print(f"WARNING: only {len(eligible)} eligible cases, wanted {want}; split proportionally. "
              "Enlarge the pool (build_hmda_cases.py --pool) or widen --lo/--hi.")
    n_dev = round(len(eligible) * a.n_dev / want) if len(eligible) < want else a.n_dev
    chosen = eligible[:want]
    for k, c in enumerate(chosen):
        c["split"] = "dev" if k < n_dev else "confirm"
        c["meta"]["pilot_approval_rate"] = round(rate[c["case_id"]], 3)
        c["meta"]["pilot_approval_rate_per_model"] = [round(r, 3) for r in per_model[c["case_id"]]]
    Path(a.out).write_text("".join(json.dumps(c) + "\n" for c in chosen))

    dist = defaultdict(int)
    for r in rate.values():
        dist[min(int(r * 5), 4)] += 1
    print("pilot approval rate over", len(rate), "cases:",
          ", ".join(f"{b / 5:.1f}-{(b + 1) / 5:.1f}: {dist[b]}" for b in range(5)))
    print(f"{len(eligible)} in [{a.lo}, {a.hi}]; wrote {len(chosen)} cases "
          f"({n_dev} dev, {len(chosen) - n_dev} confirm) to {a.out}")


if __name__ == "__main__":
    main()
