#!/usr/bin/env python3
"""Build the deterministic 64-byte-aligned binary input tape (ECL1) from pinned SEC ABS-EE CSVs."""

from __future__ import annotations

import csv
import gzip
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
TRANS_CSV = PROC_DIR / "blast2025_1_transitions.csv.gz"
PORT_CSV = PROC_DIR / "blast_nov2026_portfolio.csv.gz"
DEFAULT_OUT = ROOT / "build" / "ecl_input.bin"

MAGIC_ECL1 = 0x314C4345  # "ECL1" little-endian
VERSION = 1
N_COHORTS = 4
N_SCENARIOS = 12
MAX_HORIZON = 120

# True IFRS 9 probability weights across 4 stylized regimes:
#   E[ECL] = 0.20 * Upside(s1) + 0.50 * Baseline(s0) + 0.20 * Adverse(s4) + 0.10 * Severe(s5)
IFRS9_PROB_WEIGHTS: dict[int, float] = {
    1: 0.20,  # Stylized Upside
    0: 0.50,  # Baseline (Nov 2026 Observed)
    4: 0.20,  # Stylized Adverse Stress
    5: 0.10,  # Stylized Severe Stress
}

# 12 Stylized Transition/LGD Stress Multiplier Scenarios (multiplicative shocks; NO Vasicek or Fed DFAST mapping).
# Fixed-rate auto loans are discounted at original loan EIR (rate_shift = 0.0) across all credit stress scenarios
# per ASC 326 / IFRS 9 B5.5.44. Scenario 7 isolates pure +300 bps discounting sensitivity separately.
# Scenario 11 carries the weighted-mean input E[S] = 0.20*s1 + 0.50*s0 + 0.20*s4 + 0.10*s5 so all engines record
# the single-pass ECL(E[S]) in ECLO sec_b[12..14] and write the TRUE probability-weighted expectation E[ECL(S)]
# into Scenario 11 output slots — directly demonstrating Jensen's inequality (E[ECL(S)] != ECL(E[S])).
# (name, pd_mult, cure_mult, prepay_mult, lgd_mult, rate_shift_annual)
SCENARIOS = [
    ("Baseline (Nov 2026 Observed)", 1.00, 1.00, 1.00, 1.00, 0.0000),
    ("Stylized Upside (0.80x PD, 0.90x LGD)", 0.80, 1.15, 1.15, 0.90, 0.0000),
    ("Stylized Mild Stress (1.15x PD, 1.05x LGD)", 1.15, 0.92, 0.95, 1.05, 0.0000),
    ("Stylized Moderate Stress (1.35x PD, 1.10x LGD)", 1.35, 0.85, 0.85, 1.10, 0.0000),
    ("Stylized Adverse Stress (1.50x PD, 1.12x LGD)", 1.50, 0.80, 0.80, 1.12, 0.0000),
    ("Stylized Severe Stress (2.00x PD, 1.20x LGD)", 2.00, 0.65, 0.70, 1.20, 0.0000),
    ("Stylized Collateral Stress (1.25x PD, 1.30x LGD)", 1.25, 0.90, 0.90, 1.30, 0.0000),
    ("Discount-Rate Sensitivity (+300 bps, Non-EIR)", 1.00, 1.00, 1.00, 1.00, 0.0300),
    ("Stylized High-Roll Stress (1.75x PD, 0.70x Cure)", 1.75, 0.70, 0.80, 1.15, 0.0000),
    ("Stylized Cure Freeze (1.40x PD, 0.60x Cure)", 1.40, 0.60, 0.75, 1.15, 0.0000),
    ("Stylized Extreme Tail (2.50x PD, 0.50x Cure)", 2.50, 0.50, 0.60, 1.25, 0.0000),
    ("IFRS 9 Prob-Weighted E[ECL] (20/50/20/10)", 1.16, 0.955, 0.96, 1.024, 0.0000),
]


def align64(n: int) -> int:
    return (n + 63) & ~63


def build_input_binary(
    out_path: Path = DEFAULT_OUT,
    trans_csv: Path = TRANS_CSV,
    port_csv: Path = PORT_CSV,
) -> Path:
    # Verify Scenario 11 input multipliers equal exact probability-weighted mean E[S]
    for col in range(1, 6):
        mean_param = sum(w * SCENARIOS[idx][col] for idx, w in IFRS9_PROB_WEIGHTS.items())
        assert abs(SCENARIOS[11][col] - mean_param) < 1e-12, (
            f"Scenario 11 col {col} mismatch: {SCENARIOS[11][col]} vs {mean_param}"
        )

    trans_bytes_list = bytearray()
    n_trans = 0
    with gzip.open(trans_csv, "rt", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            c = int(row["cohort"])
            sp_raw = int(row["s_prev"])
            sp = 255 if sp_raw < 0 else sp_raw
            sc = int(row["s_curr"])
            sn = int(row["s_next"])
            assert 0 <= c < 4 and (sp == 255 or 0 <= sp < 4) and 0 <= sc < 4 and 0 <= sn < 6
            trans_bytes_list.extend((c, sp, sc, sn))
            n_trans += 1

    ead_list: list[float] = []
    rm_list: list[float] = []
    lgd_list: list[float] = []
    meta_list: list[int] = []

    with gzip.open(port_csv, "rt", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            c = int(row["cohort"])
            st = int(row["state"])
            ead = float(row["ead"])
            eir = float(row["eir"])
            rm = eir / 12.0
            rem = int(row["rem_term"])
            lgd = float(row["lgd"])
            assert 0 <= c < 4 and 0 <= st < 4 and 1 <= rem <= MAX_HORIZON
            assert math.isfinite(ead) and ead > 0.0
            assert math.isfinite(rm) and 0.0 < rm <= 5.0
            assert math.isfinite(lgd) and 0.0 < lgd <= 1.0
            ead_list.append(ead)
            rm_list.append(rm)
            lgd_list.append(lgd)
            meta_list.append((c << 16) | (st << 8) | rem)

    n_loans = len(ead_list)

    trans_stride = align64(n_trans * 4)
    loan_d_stride = align64(n_loans * 8)
    loan_m_stride = align64(n_loans * 4)
    scen_block = 512  # 5 * 12 * 8 = 480 + 32 pad
    total_bytes = 64 + scen_block + trans_stride + 3 * loan_d_stride + loan_m_stride

    out = bytearray(total_bytes)
    # Header (64 bytes)
    struct.pack_into(
        "<IIQQQQQQQ",
        out,
        0,
        MAGIC_ECL1,
        VERSION,
        n_trans,
        n_loans,
        N_COHORTS,
        N_SCENARIOS,
        MAX_HORIZON,
        0,
        total_bytes,
    )

    # Scenario arrays at offset 64
    pd_m = [s[1] for s in SCENARIOS]
    cu_m = [s[2] for s in SCENARIOS]
    pr_m = [s[3] for s in SCENARIOS]
    lg_m = [s[4] for s in SCENARIOS]
    rs_m = [s[5] / 12.0 for s in SCENARIOS]
    struct.pack_into("<12d", out, 64, *pd_m)
    struct.pack_into("<12d", out, 160, *cu_m)
    struct.pack_into("<12d", out, 256, *pr_m)
    struct.pack_into("<12d", out, 352, *lg_m)
    struct.pack_into("<12d", out, 448, *rs_m)

    off = 64 + scen_block
    out[off : off + len(trans_bytes_list)] = trans_bytes_list
    off += trans_stride

    struct.pack_into(f"<{n_loans}d", out, off, *ead_list)
    off += loan_d_stride
    struct.pack_into(f"<{n_loans}d", out, off, *rm_list)
    off += loan_d_stride
    struct.pack_into(f"<{n_loans}d", out, off, *lgd_list)
    off += loan_d_stride
    struct.pack_into(f"<{n_loans}I", out, off, *meta_list)
    off += loan_m_stride
    assert off == total_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out)
    print(
        f"[build_input] Wrote {out_path} ({total_bytes:,} B): "
        f"n_trans={n_trans:,}, n_loans={n_loans:,}, scenarios={N_SCENARIOS}, H={MAX_HORIZON}"
    )
    return out_path


if __name__ == "__main__":
    dst = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_OUT
    build_input_binary(dst)
