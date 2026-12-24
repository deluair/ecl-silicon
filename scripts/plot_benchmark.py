#!/usr/bin/env python3
"""Generate dark-mode benchmark & regulatory charts + clean hero header solely from data/benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "data" / "benchmark_results.json"
CHART_PNG = ROOT / "assets" / "ecl_benchmark.png"
HEADER_JPG = ROOT / "assets" / "header.jpg"

BG = "#0B0F17"
PANEL = "#121826"
GRID = "#222C42"
TEXT = "#E8EEF8"
MUTED = "#94A3B8"
CYAN = "#22D3EE"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
INDIGO = "#818CF8"


def render_benchmark_chart(data: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "text.color": TEXT,
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.115, right=0.968, top=0.88, bottom=0.08, wspace=0.25, hspace=0.35)

    hw = data["hardware"]["cpu_brand"]
    wl = data["workload"]
    t = data["timings"]
    sp = data["speedups"]
    emp = data["empirical_results"]
    b_arm = data["binaries"]["arm64_neon"]

    fig.suptitle(
        "ecl-silicon — Raw Apple Silicon ARM64+NEON CECL (ASC 326) & IFRS 9 Provisioning Engine",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT,
        y=0.962,
    )
    fig.text(
        0.5,
        0.922,
        f"{hw} · {wl['n_loans']:,} Real SEC Form ABS-EE Active US Auto Loans (${emp['total_ead_usd']/1e9:.2f}B EAD, Nov 2026) · "
        f"{wl['total_loan_scenario_evaluations']:,} Multi-Horizon ECL Evaluations · {b_arm['binary_bytes']:,} B Mach-O (0 libc/libm)",
        ha="center",
        fontsize=9.8,
        color=MUTED,
        parse_math=False,
    )

    # ---------------- Panel A: Execution Time (Log Scale) ----------------
    ax = axes[0, 0]
    labels = [
        "Python / NumPy\nOracle (3 reps)",
        "Matched Scalar-C\n(-O3 no-vec, 15)",
        "Matched NEON-C\n(-O3 native, 15)",
        "ARM64+NEON\n(dist/ecl_arm64, 15)",
    ]
    vals = [
        t["python_numpy"]["total"]["median_ms"],
        t["scalar_c"]["total"]["median_ms"],
        t["neon_c"]["total"]["median_ms"],
        t["arm64_neon"]["total"]["median_ms"],
    ]
    colors = [ROSE, AMBER, INDIGO, CYAN]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.56, edgecolor="none", zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(1.0, max(vals) * 32.0)
    ax.set_xlabel("Median Kernel Latency (ms, log scale — lower is faster)", fontsize=9.2)
    ax.set_title("A. Compute Latency (Native: 15 Interleaved; Python: 3 Reps)", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7, zorder=0)

    speed_tags = [
        "1.0x reference",
        f"{sp['scalar_c_vs_python']:.1f}x vs Py",
        f"{sp['neon_c_vs_python']:.1f}x vs Py",
        f"{sp['arm64_vs_python']:.1f}x vs Py | {sp['arm64_vs_neon_c']:.2f}x vs Matched NEON-C",
    ]
    for bar, v, tag in zip(bars, vals, speed_tags):
        ax.text(
            v * 1.15,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f} ms  ({tag})",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if bar == bars[-1] else "normal",
            color=CYAN if bar == bars[-1] else TEXT,
        )

    # ---------------- Panel B: 12 Stylized Stress & True Prob-Weighted Sweep ----------------
    ax = axes[0, 1]
    scens = emp["scenarios"]
    s_short = [
        "Base", "Upside", "Mild", "Mod", "Adverse", "Severe",
        "Collat", "Rate+3*", "HiRoll", "CureFr", "Tail", "E[ECL]",
    ]
    cecl_m = [s["cecl_lifetime_usd"] / 1e6 for s in scens]
    ifrs_m = [s["ifrs9_allowance_usd"] / 1e6 for s in scens]
    x = np.arange(len(s_short))
    w = 0.38
    ax.bar(x - w / 2, cecl_m, width=w, color=CYAN, label="CECL (ASC 326 Lifetime)", zorder=3)
    ax.bar(x + w / 2, ifrs_m, width=w, color=EMERALD, label="IFRS 9 (Stage 1/2/3, >30 DPD)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(s_short, rotation=32, ha="right", fontsize=8.2)
    ax.set_ylabel("Credit-Loss Allowance ($ Millions)", fontsize=9.2)
    ax.set_title("B. Stylized Stress Multipliers & True E[ECL] ($3.35B Auto)", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.1, loc="upper left")
    ax.annotate(
        f"Severe: ${cecl_m[5]:,.0f}M\n({scens[5]['cecl_pct_ead']:.1f}% EAD)",
        xy=(5 - w / 2, cecl_m[5]),
        xytext=(5.1, cecl_m[5] * 1.07),
        fontsize=7.8,
        color=AMBER,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 0.9},
    )

    # ---------------- Panel C: Credit-Score Cohort Risk Gradient & IFRS 9 Cliff ----------------
    ax = axes[1, 0]
    cohs = emp["baseline_cohorts"]
    c_lbls = ["<520 / Unsc", "520-569", "570-619", ">=620"]
    c_cecl = [c["cecl_pct_ead"] for c in cohs]
    c_ifrs = [c["ifrs9_pct_ead"] for c in cohs]
    xc = np.arange(len(c_lbls))
    ax.bar(xc - 0.19, c_cecl, width=0.36, color=CYAN, label="CECL Lifetime (% EAD)", zorder=3)
    ax.bar(xc + 0.19, c_ifrs, width=0.36, color=EMERALD, label="IFRS 9 Stage 1/2/3 (% EAD)", zorder=3)
    for i in range(len(c_lbls)):
        ax.text(xc[i] - 0.19, c_cecl[i] + 0.6, f"{c_cecl[i]:.1f}%", ha="center", fontsize=8.2, color=CYAN, fontweight="bold")
        ax.text(xc[i] + 0.19, c_ifrs[i] + 0.6, f"{c_ifrs[i]:.1f}%", ha="center", fontsize=8.2, color=EMERALD, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Baseline Allowance (% of Cohort EAD)", fontsize=9.2)
    ax.set_ylim(0, max(c_cecl) * 1.25)
    base_s = scens[0]
    ax.set_title(
        f"C. Bureau Score Cohort Gradient (Current Pool 12m->Life: {base_s['stage1_to_2_cliff_ratio']:.2f}x)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.3, loc="upper right")

    # ---------------- Panel D: 1st-vs-2nd Order Markov Violation (Reviewer-2 Test) ----------------
    ax = axes[1, 1]
    mk = emp["markov_diagnostic"]
    p_cc = 100.0 * mk["p_roll_clean_current"]
    p_dc = 100.0 * mk["p_roll_cured_current"]
    p_30c = 100.0 * mk["p_def_30_from_current"]
    p_30d = 100.0 * mk["p_def_30_from_delinq"]
    cats = [
        "Current -> Bad\n(Clean t-1=Curr)",
        "Current -> Bad\n(Cured t-1=Delinq)",
        "31-59 DPD -> Def\n(New t-1=Curr)",
        "31-59 DPD -> Def\n(Repeat t-1=Delinq)",
    ]
    mvals = [p_cc, p_dc, p_30c, p_30d]
    mcols = [EMERALD, ROSE, INDIGO, AMBER]
    xm = np.arange(len(cats))
    mbars = ax.bar(xm, mvals, width=0.52, color=mcols, zorder=3)
    for b, mv in zip(mbars, mvals):
        ax.text(b.get_x() + b.get_width() / 2, mv + 0.8, f"{mv:.2f}%", ha="center", fontsize=8.8, fontweight="bold", color=TEXT)
    ax.set_xticks(xm)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylabel("Observed 1-Month Transition Probability (%)", fontsize=9.2)
    ax.set_ylim(0, max(mvals) * 1.30)
    ax.set_title(
        f"D. 1st-Order Markov Rejected: X2={mk['chi2_total']:,.1f} (df={mk['df']}, log10p={mk['p_value_log10_approx']:.2f})",
        fontsize=10.4,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.text(
        0.97,
        0.92,
        f"Composite Relapse: {mk['cure_relapse_ratio']:.2f}x\n"
        f"Default-Only Relapse: {mk['default_only_relapse_ratio']:.2f}x\n"
        f"({mk['n_triples']:,} triples; {mk['sparse_expected_cells_lt_5']}/{mk['total_contingency_cells']} cells E<5)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color=ROSE,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": ROSE, "lw": 1.0},
    )

    CHART_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PNG, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"[plot] Wrote {CHART_PNG.relative_to(ROOT)} ({CHART_PNG.stat().st_size:,} B)")


def render_header_jpg(data: dict) -> None:
    """Render a clean, dark-mode hero banner (1600x520 JPEG, NO premature status labels)."""
    fig = plt.figure(figsize=(16, 5.2), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    for gx in np.linspace(0.5, 15.5, 31):
        ax.plot([gx, gx], [0.2, 5.0], color="#162033", lw=0.6, alpha=0.55)
    for gy in np.linspace(0.4, 4.8, 12):
        ax.plot([0.3, 15.7], [gy, gy], color="#162033", lw=0.6, alpha=0.55)

    emp = data["empirical_results"]
    sp = data["speedups"]
    b_arm = data["binaries"]["arm64_neon"]
    t_arm = data["timings"]["arm64_neon"]["total"]["median_ms"]
    base = emp["scenarios"][0]

    horizons = np.array([1, 3, 6, 12, 24, 36, 48, 60, 84, 120], dtype=float)
    hx = 10.6 + (horizons / 120.0) * 3.85
    y_nudges = {0: -0.04, 1: -0.02, 2: -0.08, 3: 0.10}
    for st_idx, col, lbl in [(0, CYAN, "Current"), (1, EMERALD, "31-59 DPD"), (2, AMBER, "60-89 DPD"), (3, ROSE, "90+ DPD")]:
        chk = emp["baseline_states"][st_idx]["pool_cum_pd_checkpoints"]
        ys = np.array([chk[str(int(h))] for h in horizons])
        hy = 1.15 + ys * 2.85
        ax.plot(hx, hy, color=col, lw=2.3, alpha=0.92)
        ax.fill_between(hx, 1.15, hy, color=col, alpha=0.06)
        ax.text(
            hx[-1] + 0.10,
            hy[-1] + y_nudges[st_idx],
            f"{lbl} ({100*ys[-1]:.0f}%)",
            color=col,
            fontsize=8.6,
            va="center",
            fontweight="bold",
            parse_math=False,
        )
    ax.text(12.6, 4.35, "120-Month Cumulative Default Curves", color=MUTED, fontsize=9.5, ha="center", fontweight="bold", parse_math=False)
    ax.text(12.6, 0.85, "SEC Form ABS-EE Empirical Markov P^t (Nov 2026)", color=MUTED, fontsize=8.5, ha="center", parse_math=False)

    ax.text(0.85, 3.85, "ecl-silicon", fontsize=44, fontweight="bold", color=TEXT, parse_math=False)
    ax.text(
        0.88,
        3.12,
        "Raw Apple Silicon ARM64+NEON CECL (ASC 326) & IFRS 9 Credit-Loss Engine",
        fontsize=14.5,
        color=CYAN,
        fontweight="bold",
        parse_math=False,
    )
    ax.text(
        0.88,
        2.58,
        f"Multi-State Delinquency Markov Chains · 1st-vs-2nd Order Markov Test · Stylized Stress & True E[ECL]\n"
        f"{data['workload']['n_loans']:,} Real SEC Form ABS-EE US Auto Loans (${emp['total_ead_usd']/1e9:.2f}B EAD) · 0 libc/libm Imports",
        fontsize=10.6,
        color=MUTED,
        linespacing=1.45,
        parse_math=False,
    )

    pills = [
        (f"{t_arm:.2f} ms", f"{sp['arm64_vs_python']:.0f}x vs Py | {sp['arm64_vs_neon_c']:.2f}x Matched NEON-C", CYAN),
        (f"{b_arm['binary_bytes']/1024:.1f} KiB", f"{b_arm['neon_2d_fp64_opcodes']} FP64 .2d · 0 imports", EMERALD),
        (f"{base['stage1_to_2_cliff_ratio']:.2f}x Cliff", f"CECL ${base['cecl_lifetime_usd']/1e6:.0f}M vs IFRS 9 ${base['ifrs9_allowance_usd']/1e6:.0f}M", AMBER),
        (f"{emp['markov_diagnostic']['cure_relapse_ratio']:.2f}x Relapse", f"Markov X2={emp['markov_diagnostic']['chi2_total']:,.0f} (df=60)", ROSE),
    ]
    px = 0.85
    for big, sub, col in pills:
        box = FancyBboxPatch(
            (px, 0.65), 2.25, 1.15, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=PANEL, edgecolor=col, linewidth=1.3
        )
        ax.add_patch(box)
        ax.text(px + 0.14, 1.38, big, fontsize=15, fontweight="bold", color=col, parse_math=False)
        ax.text(px + 0.14, 0.88, sub, fontsize=7.6, color=MUTED, parse_math=False)
        px += 2.42

    tmp_png = ROOT / "build" / "_header_tmp.png"
    tmp_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp_png, dpi=100, facecolor=BG)
    plt.close(fig)
    HEADER_JPG.parent.mkdir(parents=True, exist_ok=True)
    Image.open(tmp_png).convert("RGB").save(HEADER_JPG, "JPEG", quality=93, optimize=True)
    tmp_png.unlink(missing_ok=True)
    print(f"[plot] Wrote {HEADER_JPG.relative_to(ROOT)} ({HEADER_JPG.stat().st_size:,} B)")


def main() -> int:
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    render_benchmark_chart(data)
    render_header_jpg(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
