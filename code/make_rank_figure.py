"""Figure: noise-aware 95% rank intervals of published ISTD and SBU methods (results/rank_intervals_*.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TIER_SHADE = ["#e8eef7", "#ffffff"]


def panel(ax, res, d, title):
    seed = res[f"{d}|all|seed_abs"]["rows"]; beyond = {r["method"]: r for r in res[f"{d}|all|beyond"]["rows"]}
    n = len(seed)
    for i, r in enumerate(seed):
        y = n - i
        if r["tier"] % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color=TIER_SHADE[0], zorder=0, lw=0)
        b = beyond[r["method"]]
        ax.plot([b["rank_lo"], b["rank_hi"]], [y + 0.14, y + 0.14], color="#9fb4d1", lw=3.2, solid_capstyle="butt",
                label="seed + test-set sampling" if i == 0 else None)
        ax.plot([r["rank_lo"], r["rank_hi"]], [y - 0.14, y - 0.14], color="#1f4e8c", lw=3.2, solid_capstyle="butt",
                label="seed noise (fixed test set)" if i == 0 else None)
        ax.plot(r["published_rank"], y, "o", ms=4.5, mfc="white", mec="#222222", mew=1.1, zorder=3,
                label="published rank" if i == 0 else None)
        ax.text(0.35, y, f"{r['method']} ({r['year']}) {r['ber']:.2f}", ha="right", va="center", fontsize=7)
        ax.text(n + 0.75, y, f"T{r['tier']}", ha="left", va="center", fontsize=6.5, color="#555555")
    ax.set_xlim(0.5, n + 0.5); ax.set_ylim(0.4, n + 0.6)
    ax.set_xticks(range(1, n + 1)); ax.tick_params(axis="x", labelsize=7); ax.set_yticks([])
    ax.set_xlabel("rank (1 = lowest BER)", fontsize=8)
    ax.set_title(title, fontsize=9)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)


def main():
    p = sorted((ROOT / "results").glob("rank_intervals_*.json"))[-1]
    res = json.loads(p.read_text())["results"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    panel(axes[0], res, "ISTD", "ISTD (published BER from each paper)")
    panel(axes[1], res, "SBU", "SBU (published BER from each paper)")
    fig.subplots_adjust(left=0.19, right=0.95, wspace=0.95, bottom=0.24, top=0.92)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.55, 0.0))
    out = ROOT / "paper" / "figures" / "fig_rank_intervals"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=200); print(out, p.name)


if __name__ == "__main__":
    main()
