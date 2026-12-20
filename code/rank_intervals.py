"""Noise-aware rank intervals for the published ISTD and SBU leaderboards.

Each method's published BER (from its own paper, paper/leaderboard.tsv, checked rows only) is one run.
Given a per-run noise model, we ask which ranks are consistent with the published numbers:
  draw mu_i ~ N(published_i, sigma_i^2) independently, rank the draws (1 = lowest BER), repeat R times,
  and report each method's 95% rank interval, P(rank 1), and noise-aware tiers.
Noise models (all from the latest results/mdd_analysis_*.json):
  seed_abs  : sigma_i = pooled seed SD (fixed test set, absolute; measured at our models' BER level)
  seed_rel  : sigma_i = (pooled seed SD / mean BER of the measured models) * published_i (noise scales with BER)
  beyond    : sigma_i^2 = seed SD^2 + sd_t^2 / 2 (adds test-sampling variation; claim meant to hold beyond the test set)
Tiers: methods sorted by published BER; a new tier starts when a method's BER exceeds the tier's best by more than
1.96 * sqrt(sigma_best^2 + sigma_j^2) (the one-run minimum detectable difference for that pair).
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"ISTD": "istd_native_with_fdrnet_sddnet", "SBU": "sbu_original"}
R = 20000
RECENT = 2019


def noise(mdd, model, ber):
    s = mdd["sigma_s_pooled"]
    if model == "seed_abs":
        return np.full_like(ber, s)
    if model == "seed_rel":
        level = np.mean([np.mean(v) for v in mdd["seed_ber"].values()])
        return s / level * ber
    if model == "beyond":
        return np.full_like(ber, np.sqrt(s ** 2 + mdd["mdd"]["1"]["sd_t"] ** 2 / 2))
    raise ValueError(model)


def analyse(names, years, ber, sig, rng):
    draws = rng.normal(ber, sig, size=(R, len(ber)))
    ranks = draws.argsort(1).argsort(1) + 1
    lo, hi = np.percentile(ranks, [2.5, 97.5], axis=0)
    p1 = (ranks == 1).mean(0)
    order = np.argsort(ber)
    tiers, t, head = {}, 1, order[0]
    for j in order:
        if ber[j] - ber[head] > 1.96 * np.sqrt(sig[head] ** 2 + sig[j] ** 2):
            t += 1; head = j
        tiers[j] = t
    rows = []
    for rank0, j in enumerate(order, 1):
        rows.append({"method": names[j], "year": years[j], "ber": float(ber[j]), "sigma": round(float(sig[j]), 4),
                     "published_rank": rank0, "rank_lo": int(lo[j]), "rank_hi": int(hi[j]),
                     "p_rank1": round(float(p1[j]), 4), "tier": tiers[j]})
    return {"n_methods": len(ber), "n_tiers": t, "rows": rows,
            "n_rank_interval_width_ge3": int(sum(r["rank_hi"] - r["rank_lo"] >= 2 for r in rows)),
            "top_set": [r["method"] for r in rows if r["rank_lo"] == 1],
            "top_p_rank1": rows[0]["p_rank1"], "top_tier_size": sum(r["tier"] == 1 for r in rows)}


def main():
    mdd_p = sorted((ROOT / "results").glob("mdd_analysis_*.json"))[-1]
    mdd_all = json.loads(mdd_p.read_text())["results"]
    rows = [r for r in csv.DictReader(open(ROOT / "paper" / "leaderboard.tsv"), delimiter="\t")
            if r["checked"].strip().lower() == "yes" and r["own_ber"]]
    rng = np.random.default_rng(20261220)
    out = {}
    for d, key in KEYS.items():
        rs = [r for r in rows if r["dataset"] == d]
        for subset in ("all", "recent"):
            sel = [r for r in rs if subset == "all" or int(r["year"]) >= RECENT]
            names = [r["paper"] for r in sel]; years = [int(r["year"]) for r in sel]
            ber = np.array([float(r["own_ber"]) for r in sel])
            for model in ("seed_abs", "seed_rel", "beyond"):
                sig = noise(mdd_all[key], model, ber)
                out[f"{d}|{subset}|{model}"] = analyse(names, years, ber, sig, rng)
    ts = time.strftime("%Y%m%d_%H%M%S")
    res = {"experiment": "rank_intervals", "created": ts,
           "config": {"input": "paper/leaderboard.tsv (checked rows; each method's BER from its own paper)",
                      "mdd_source": mdd_p.name, "draws": R, "seed": 20261220, "recent_from_year": RECENT,
                      "rank": "1 = lowest BER; 95% interval = 2.5th-97.5th percentile of simulated ranks",
                      "caveat": "published numbers come from different papers' evaluation code; noise measured on our runs"},
           "results": out}
    p = ROOT / "results" / f"rank_intervals_{ts}.json"; p.write_text(json.dumps(res, indent=1)); print(p)
    for k, v in out.items():
        print(f"\n{k}: {v['n_methods']} methods, {v['n_tiers']} tiers, top set {v['top_set']}, "
              f"P(top is rank 1) {v['top_p_rank1']}")
        for r in v["rows"]:
            print(f"  {r['published_rank']:2d} {r['method']:14s} {r['year']} BER {r['ber']:5.2f}  "
                  f"rank [{r['rank_lo']},{r['rank_hi']}]  P1 {r['p_rank1']:.3f}  tier {r['tier']}")


if __name__ == "__main__":
    main()
