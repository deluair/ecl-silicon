#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness & full empirical receipt generator for ecl-silicon.

Reads pinned build/ecl_input.bin, runs trials across:
  - Python/NumPy/SciPy reference oracle (baselines/python/ecl_oracle.py, 1 warmup + 3 measured reps)
  - Matched Scalar-C baseline (-O3 -fno-tree-vectorize -fno-slp-vectorize, 3 warmup + 15 interleaved)
  - 100% Matched NEON-C baseline (-O3 -mcpu=native, <arm_neon.h>, 3 warmup + 15 interleaved)
  - Raw Apple Silicon ARM64+NEON Mach-O kernel (dist/ecl_arm64, 0 libc/libm imports, 3 warmup + 15 interleaved)

Writes immutable empirical & timing receipt to data/benchmark_results.json.
"""

from __future__ import annotations

import csv
import ctypes
import decimal
import gzip
import hashlib
import json
import math
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as scipy_chi2

ROOT = Path(__file__).resolve().parent.parent
INPUT_BIN = ROOT / "build" / "ecl_input.bin"
TRANS_CSV = ROOT / "data" / "processed" / "blast2025_1_transitions.csv.gz"
PORT_CSV = ROOT / "data" / "processed" / "blast_nov2026_portfolio.csv.gz"
BUILD_DIR = ROOT / "build"
DIST_BIN = ROOT / "dist" / "ecl_arm64"
C_SCALAR_BIN = BUILD_DIR / "ecl_c"
C_SIMD_BIN = BUILD_DIR / "ecl_c_simd"
PY_ORACLE = ROOT / "baselines" / "python" / "ecl_oracle.py"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

SCENARIO_NAMES = [
    "Baseline (Nov 2026 Observed)",
    "Stylized Upside (0.80x PD, 0.90x LGD)",
    "Stylized Mild Stress (1.15x PD, 1.05x LGD)",
    "Stylized Moderate Stress (1.35x PD, 1.10x LGD)",
    "Stylized Adverse Stress (1.50x PD, 1.12x LGD)",
    "Stylized Severe Stress (2.00x PD, 1.20x LGD)",
    "Stylized Collateral Stress (1.25x PD, 1.30x LGD)",
    "Discount-Rate Sensitivity (+300 bps, Non-EIR)",
    "Stylized High-Roll Stress (1.75x PD, 0.70x Cure)",
    "Stylized Cure Freeze (1.40x PD, 0.60x Cure)",
    "Stylized Extreme Tail (2.50x PD, 0.50x Cure)",
    "IFRS 9 Prob-Weighted E[ECL] (20/50/20/10)",
]

COHORT_LABELS = [
    "Deep Subprime (<520 / Unscored)",
    "Subprime Low (520-569)",
    "Subprime Mid (570-619)",
    "Near-Prime+ (>=620)",
]

STATE_LABELS = ["Current (<=30 DPD)", "31-59 DPD", "60-89 DPD", "90+ DPD", "Prepay/Paid-Off", "Default"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ticks_to_ns(ticks: int, freq: int) -> int:
    """Overflow-safe integer conversion from hardware ticks to nanoseconds."""
    return (ticks // freq) * 1_000_000_000 + ((ticks % freq) * 1_000_000_000) // freq


def parse_eclo(path: Path) -> tuple[dict, np.ndarray]:
    raw = path.read_bytes()
    assert len(raw) == 4096, f"Bad output size {len(raw)}"
    magic, ver, freq, t_tot, t_s1, t_s2, t_s3, n_trans, n_loans = struct.unpack_from(
        "<IIQQQQQQQ", raw, 0
    )
    assert magic == 0x4F4C4345 and ver == 1
    vals = np.frombuffer(raw, dtype="<f8", count=504, offset=64).copy()
    hdr = {
        "cntfrq_el0": int(freq),
        "ticks_total": int(t_tot),
        "ticks_stage1": int(t_s1),
        "ticks_stage2": int(t_s2),
        "ticks_stage3": int(t_s3),
        "ns_total": ticks_to_ns(int(t_tot), int(freq)),
        "ns_stage1": ticks_to_ns(int(t_s1), int(freq)),
        "ns_stage2": ticks_to_ns(int(t_s2), int(freq)),
        "ns_stage3": ticks_to_ns(int(t_s3), int(freq)),
        "n_trans": int(n_trans),
        "n_loans": int(n_loans),
    }
    return hdr, vals


def analyze_second_order_c2() -> dict:
    """Compute sparse expected cell count (<5) and Current->Default relapse contrast from C2."""
    c2 = np.zeros((4, 4, 6), dtype=np.int64)
    with gzip.open(TRANS_CSV, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = int(row["s_prev"])
            if sp >= 0:
                c2[sp, int(row["s_curr"]), int(row["s_next"])] += 1
    sparse = 0
    total = 0
    for j in range(4):
        obs = c2[:, j, :].astype(np.float64)
        grand = float(obs.sum())
        exp_cnt = (obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True)) / grand
        sparse += int(np.sum(exp_cnt < 5.0))
        total += int(exp_cnt.size)
    cc_tot = float(c2[0, 0, :].sum())
    dc_tot = float(c2[1:4, 0, :].sum())
    p_def_cc = float(c2[0, 0, 5]) / cc_tot if cc_tot > 0 else 0.0
    p_def_dc = float(c2[1:4, 0, 5].sum()) / dc_tot if dc_tot > 0 else 0.0
    return {
        "sparse_cells": sparse,
        "total_cells": total,
        "p_def_clean_current": p_def_cc,
        "p_def_cured_current": p_def_dc,
        "default_only_relapse_ratio": p_def_dc / p_def_cc if p_def_cc > 0 else 0.0,
    }


_LIBM_FMA = ctypes.CDLL("/usr/lib/libSystem.B.dylib").fma
_LIBM_FMA.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
_LIBM_FMA.restype = ctypes.c_double


def _sim_exp_2d_scalar(x: float) -> float:
    """Bit-faithful simulation of ARM64/NEON Cody-Waite + degree-13 Estrin exp_2d using hardware FMA."""
    fma = _LIBM_FMA
    x = max(-700.0, min(700.0, x))
    inv_ln2 = 1.44269504088896340736
    ln2_hi = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEE00000))[0]
    ln2_lo = struct.unpack("<d", struct.pack("<Q", 0x3DEA39EF35793C76))[0]
    k_f = float(round(x * inv_ln2))
    k_i = int(k_f)
    r = fma(-k_f, ln2_hi, x)
    r = fma(-k_f, ln2_lo, r)
    scale = struct.unpack("<d", struct.pack("<Q", (k_i + 1023) << 52))[0]
    r2 = r * r
    r4 = r2 * r2
    r8 = r4 * r4
    c = [1.0 / math.factorial(k) for k in range(14)]
    p01 = fma(r, c[1], c[0])
    p23 = fma(r, c[3], c[2])
    p45 = fma(r, c[5], c[4])
    p67 = fma(r, c[7], c[6])
    q0 = fma(r2, p23, p01)
    q1 = fma(r2, p67, p45)
    p89 = fma(r, c[9], c[8])
    p1011 = fma(r, c[11], c[10])
    p1213 = fma(r, c[13], c[12])
    s0 = fma(r4, q1, q0)
    q2 = fma(r2, p1011, p89)
    s1 = fma(r4, p1213, q2)
    poly = fma(r8, s1, s0)
    return poly * scale


def measure_exp_2d_ulp() -> dict:
    """Measure exact worst-case ULP error of inline exp_2d vs 50-digit Decimal exp(x)."""
    ctx = decimal.Context(prec=50)

    def exact_ulp_err(x: float, got: float) -> float:
        ref_d = ctx.exp(decimal.Decimal.from_float(x))
        ref_f = float(ref_d)
        u_step = decimal.Decimal.from_float(math.ulp(ref_f))
        return float(abs(decimal.Decimal.from_float(got) - ref_d) / u_step)

    max_ulp_port = 0.0
    worst_x_port = 0.0
    with gzip.open(PORT_CSV, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rm = float(row["eir"]) / 12.0
            rem = int(row["rem_term"])
            for x in (-rm, -rm * rem):
                got = _sim_exp_2d_scalar(x)
                ref = math.exp(x)
                # Fast pre-filter: only compute 50-digit Decimal when within >= 1 ULP of libm exp
                if abs(got - ref) >= math.ulp(ref):
                    u = exact_ulp_err(x, got)
                    if u > max_ulp_port:
                        max_ulp_port = u
                        worst_x_port = x

    max_ulp_wide = 0.0
    worst_x_wide = 0.0
    for x in np.linspace(-600.0, 60.0, 20001):
        xf = float(x)
        got = _sim_exp_2d_scalar(xf)
        ref = math.exp(xf)
        if abs(got - ref) >= math.ulp(ref):
            u = exact_ulp_err(xf, got)
            if u > max_ulp_wide:
                max_ulp_wide = u
                worst_x_wide = xf

    return {
        "max_ulp_real_portfolio": round(max_ulp_port, 5),
        "worst_x_real_portfolio": round(worst_x_port, 6),
        "max_ulp_wide_m600_to_60": round(max_ulp_wide, 5),
        "worst_x_wide": round(worst_x_wide, 6),
    }


def unpack_results(vals: np.ndarray) -> dict:
    p_pool = vals[0:36].reshape(6, 6).tolist()
    p_coh = vals[36:180].reshape(4, 6, 6).tolist()
    chi2_by_state = vals[180:184].tolist()
    chi2_total = float(vals[184])
    chi2_df = float(vals[185])
    n_triples = round(float(vals[186]))
    p_roll_cc = float(vals[187])
    p_roll_dc = float(vals[188])
    p_def_30_curr = float(vals[189])
    p_def_30_del = float(vals[190])
    total_ead = float(vals[191])
    mean_input_ecl_12m = float(vals[192])
    mean_input_cecl_life = float(vals[193])
    mean_input_ifrs9 = float(vals[194])

    ecl_12m = vals[196:208].tolist()
    ecl_life = vals[208:220].tolist()
    ifrs9 = vals[220:232].tolist()
    stg1_12m = vals[232:244].tolist()
    stg1_life = vals[244:256].tolist()
    stg2_life = vals[256:268].tolist()
    stg3_life = vals[268:280].tolist()

    cohort_ead = vals[280:284].tolist()
    cohort_ecl_12m = vals[284:288].tolist()
    cohort_ecl_life = vals[288:292].tolist()
    cohort_ifrs9 = vals[292:296].tolist()
    state_ead = vals[296:300].tolist()
    state_ecl_12m = vals[300:304].tolist()
    state_ecl_life = vals[304:308].tolist()
    state_counts = [round(x) for x in vals[308:312].tolist()]

    pool_pd_chk = vals[312:352].reshape(4, 10).tolist()
    coh_pd_chk = vals[352:400].reshape(4, 4, 3).tolist()

    logsf = float(scipy_chi2.logsf(chi2_total, chi2_df))
    if not math.isfinite(logsf):
        k2 = chi2_df / 2.0
        x2 = chi2_total / 2.0
        logsf = -x2 + (k2 - 1.0) * math.log(x2) - math.lgamma(k2)
    p_log10 = logsf / math.log(10.0)
    p_sf = float(scipy_chi2.sf(chi2_total, chi2_df))
    c2_stats = analyze_second_order_c2()

    return {
        "total_ead_usd": total_ead,
        "P_pool": p_pool,
        "P_coh": p_coh,
        "markov_diagnostic": {
            "chi2_by_state": chi2_by_state,
            "chi2_total": chi2_total,
            "df": round(chi2_df),
            "p_value_log10_approx": round(p_log10, 2),
            "p_value_log10_exact": round(p_log10, 4),
            "p_value_str": "< 1e-300" if p_sf == 0.0 else f"{p_sf:.3e}",
            "sparse_expected_cells_lt_5": c2_stats["sparse_cells"],
            "total_contingency_cells": c2_stats["total_cells"],
            "n_triples": n_triples,
            "p_roll_clean_current": p_roll_cc,
            "p_roll_cured_current": p_roll_dc,
            "cure_relapse_ratio": p_roll_dc / p_roll_cc if p_roll_cc > 0 else 0.0,
            "p_def_clean_current": c2_stats["p_def_clean_current"],
            "p_def_cured_current": c2_stats["p_def_cured_current"],
            "default_only_relapse_ratio": c2_stats["default_only_relapse_ratio"],
            "p_def_30_from_current": p_def_30_curr,
            "p_def_30_from_delinq": p_def_30_del,
        },
        "prob_weighted_ifrs9_nonlinearity": {
            "weights": {"upside_s1": 0.20, "baseline_s0": 0.50, "adverse_s4": 0.20, "severe_s5": 0.10},
            "true_expected_ecl_12m_usd": ecl_12m[11],
            "mean_input_ecl_12m_usd": mean_input_ecl_12m,
            "jensen_gap_12m_usd": ecl_12m[11] - mean_input_ecl_12m,
            "true_expected_cecl_usd": ecl_life[11],
            "mean_input_cecl_usd": mean_input_cecl_life,
            "jensen_gap_cecl_usd": ecl_life[11] - mean_input_cecl_life,
            "true_expected_ifrs9_usd": ifrs9[11],
            "mean_input_ifrs9_usd": mean_input_ifrs9,
            "jensen_gap_ifrs9_usd": ifrs9[11] - mean_input_ifrs9,
        },
        "scenarios": [
            {
                "id": s,
                "name": SCENARIO_NAMES[s],
                "ecl_12m_usd": ecl_12m[s],
                "cecl_lifetime_usd": ecl_life[s],
                "ifrs9_allowance_usd": ifrs9[s],
                "cecl_pct_ead": 100.0 * ecl_life[s] / total_ead,
                "ifrs9_pct_ead": 100.0 * ifrs9[s] / total_ead,
                "cecl_to_ifrs9_ratio": ecl_life[s] / ifrs9[s],
                "stage1_12m_usd": stg1_12m[s],
                "stage1_life_usd": stg1_life[s],
                "stage1_to_2_cliff_ratio": stg1_life[s] / stg1_12m[s],
                "stage2_life_usd": stg2_life[s],
                "stage3_life_usd": stg3_life[s],
            }
            for s in range(12)
        ],
        "baseline_cohorts": [
            {
                "id": c,
                "label": COHORT_LABELS[c],
                "ead_usd": cohort_ead[c],
                "ecl_12m_usd": cohort_ecl_12m[c],
                "cecl_lifetime_usd": cohort_ecl_life[c],
                "ifrs9_allowance_usd": cohort_ifrs9[c],
                "cecl_pct_ead": 100.0 * cohort_ecl_life[c] / cohort_ead[c],
                "ifrs9_pct_ead": 100.0 * cohort_ifrs9[c] / cohort_ead[c],
                "current_12m_pd": coh_pd_chk[c][0][0],
                "current_60m_pd": coh_pd_chk[c][0][1],
                "current_120m_pd": coh_pd_chk[c][0][2],
            }
            for c in range(4)
        ],
        "baseline_states": [
            {
                "id": st,
                "label": STATE_LABELS[st],
                "loan_count": state_counts[st],
                "ead_usd": state_ead[st],
                "ecl_12m_usd": state_ecl_12m[st],
                "cecl_lifetime_usd": state_ecl_life[st],
                "cecl_pct_ead": 100.0 * state_ecl_life[st] / state_ead[st],
                "pool_cum_pd_checkpoints": {
                    str(h): pool_pd_chk[st][k]
                    for k, h in enumerate([1, 3, 6, 12, 24, 36, 48, 60, 84, 120])
                },
            }
            for st in range(4)
        ],
    }


def inspect_arm64_binary() -> dict:
    dis = subprocess.run(["otool", "-tvj", str(DIST_BIN)], capture_output=True, text=True, check=True).stdout
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    neon_2d = [ln for ln in insns if re.search(r"\.2d\b", ln)]
    fp64_mnem = re.compile(r"\t(fadd|fsub|fmul|fmla|fmls|fmin|fmax|frintn|fcvtzs)\.2d\b")
    neon_2d_fp64 = [ln for ln in neon_2d if fp64_mnem.search(ln)]
    neon_2d_other = len(neon_2d) - len(neon_2d_fp64)
    ldp_q = [ln for ln in insns if re.search(r"\b(ldp|stp)\s+q\d+,\s*q\d+", ln)]
    nm = subprocess.run(["nm", "-u", str(DIST_BIN)], check=False, capture_output=True, text=True)
    return {
        "binary_bytes": DIST_BIN.stat().st_size,
        "total_instructions": len(insns),
        "neon_2d_opcodes": len(neon_2d),
        "neon_2d_fp64_opcodes": len(neon_2d_fp64),
        "neon_2d_int_perm_opcodes": neon_2d_other,
        "ldp_stp_q_opcodes": len(ldp_q),
        "nm_u_empty": nm.returncode == 0 and nm.stdout.strip() == "",
    }


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out_py = BUILD_DIR / "bench_out_py.bin"
    out_c = BUILD_DIR / "bench_out_c.bin"
    out_cs = BUILD_DIR / "bench_out_csimd.bin"
    out_arm = BUILD_DIR / "bench_out_arm64.bin"

    cpu_brand = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
    ).stdout.strip()

    # 1. Python/NumPy oracle (1 warmup + 3 measured reps)
    py_ns_tot, py_ns_s1, py_ns_s2, py_ns_s3 = [], [], [], []
    print("[benchmark] Running Python/NumPy/SciPy oracle (1 warmup + 3 measured reps)...")
    for r in range(4):
        subprocess.run([sys.executable, str(PY_ORACLE), str(INPUT_BIN), str(out_py)], check=True, stdout=subprocess.DEVNULL)
        h, v_py = parse_eclo(out_py)
        if r >= 1:
            py_ns_tot.append(h["ns_total"])
            py_ns_s1.append(h["ns_stage1"])
            py_ns_s2.append(h["ns_stage2"])
            py_ns_s3.append(h["ns_stage3"])

    # 2. Interleaved native benchmarks (3 warmup + 15 measured interleaved reps)
    print("[benchmark] Running interleaved native trials (3 warmup + 15 measured reps per engine)...")
    native_engines = [
        ("scalar_c", C_SCALAR_BIN, out_c),
        ("neon_c", C_SIMD_BIN, out_cs),
        ("arm64_neon", DIST_BIN, out_arm),
    ]
    samples = {k: {"tot": [], "s1": [], "s2": [], "s3": [], "freq": 0} for k, _, _ in native_engines}

    for rep in range(18):
        order = native_engines[rep % 3 :] + native_engines[: rep % 3]
        for key, binp, outp in order:
            subprocess.run([str(binp), str(INPUT_BIN), str(outp)], check=True)
            h, _ = parse_eclo(outp)
            samples[key]["freq"] = h["cntfrq_el0"]
            if rep >= 3:
                samples[key]["tot"].append(h["ns_total"])
                samples[key]["s1"].append(h["ns_stage1"])
                samples[key]["s2"].append(h["ns_stage2"])
                samples[key]["s3"].append(h["ns_stage3"])

    # Accuracy receipts against Python/NumPy oracle
    _, v_py = parse_eclo(out_py)
    accuracy = {}
    for key, _, outp in native_engines:
        _, v = parse_eclo(outp)
        rel = np.abs(v - v_py) / np.maximum(1.0, np.abs(v_py))
        accuracy[key] = {
            "max_rel_error": float(np.max(rel)),
            "max_abs_error": float(np.max(np.abs(v - v_py))),
            "all_finite": bool(np.all(np.isfinite(v))),
            "all_nonnegative": bool(np.all(v >= 0.0)),
        }
        assert accuracy[key]["max_rel_error"] < 1e-12, f"Accuracy gate failed for {key}: {accuracy[key]}"
        assert accuracy[key]["all_nonnegative"], f"Negative output detected in {key}"

    exp_ulp = measure_exp_2d_ulp()

    def summarize(arr_ns: list[int]) -> dict:
        ms = [x / 1e6 for x in arr_ns]
        return {
            "median_ms": float(np.median(ms)),
            "min_ms": float(np.min(ms)),
            "p90_ms": float(np.percentile(ms, 90)),
            "mean_ms": float(np.mean(ms)),
            "reps_ms": [round(x, 4) for x in ms],
        }

    py_med = float(np.median([x / 1e6 for x in py_ns_tot]))
    sc_med = float(np.median([x / 1e6 for x in samples["scalar_c"]["tot"]]))
    nc_med = float(np.median([x / 1e6 for x in samples["neon_c"]["tot"]]))
    arm_med = float(np.median([x / 1e6 for x in samples["arm64_neon"]["tot"]]))

    h_arm, v_arm = parse_eclo(out_arm)
    n_loans = h_arm["n_loans"]
    n_evals = n_loans * 12

    receipt = {
        "schema_version": 2,
        "hardware": {
            "cpu_brand": cpu_brand,
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
        },
        "protocol": {
            "native_warmup_reps": 3,
            "native_measured_interleaved_reps": 15,
            "python_warmup_reps": 1,
            "python_measured_reps": 3,
            "matched_optimizations": "All 3 native engines share identical dPD_disc, pre-t0 workspace init, Stage 2 checkpoints, and post-loop reductions; NEON-C and ARM64 additionally share identical inline clamped Estrin exp_2d, 4-scenario Stage 2, 4-month unrolling, and 12 accumulators.",
        },
        "workload": {
            "n_transitions": h_arm["n_trans"],
            "n_loans": n_loans,
            "n_cohorts": 4,
            "n_scenarios": 12,
            "max_horizon_months": 120,
            "total_loan_scenario_evaluations": n_evals,
            "input_sha256": sha256_file(INPUT_BIN),
            "input_bytes": INPUT_BIN.stat().st_size,
        },
        "binaries": {
            "arm64_neon": {
                "path": "dist/ecl_arm64",
                "sha256": sha256_file(DIST_BIN),
                "cntfrq_el0": samples["arm64_neon"]["freq"],
                **inspect_arm64_binary(),
            },
            "neon_c": {
                "path": "build/ecl_c_simd",
                "sha256": sha256_file(C_SIMD_BIN),
                "cntfrq_el0": samples["neon_c"]["freq"],
                "binary_bytes": C_SIMD_BIN.stat().st_size,
            },
            "scalar_c": {
                "path": "build/ecl_c",
                "sha256": sha256_file(C_SCALAR_BIN),
                "cntfrq_el0": samples["scalar_c"]["freq"],
                "binary_bytes": C_SCALAR_BIN.stat().st_size,
            },
        },
        "timings": {
            "python_numpy": {
                "total": summarize(py_ns_tot),
                "stage1": summarize(py_ns_s1),
                "stage2": summarize(py_ns_s2),
                "stage3": summarize(py_ns_s3),
            },
            "scalar_c": {
                "total": summarize(samples["scalar_c"]["tot"]),
                "stage1": summarize(samples["scalar_c"]["s1"]),
                "stage2": summarize(samples["scalar_c"]["s2"]),
                "stage3": summarize(samples["scalar_c"]["s3"]),
            },
            "neon_c": {
                "total": summarize(samples["neon_c"]["tot"]),
                "stage1": summarize(samples["neon_c"]["s1"]),
                "stage2": summarize(samples["neon_c"]["s2"]),
                "stage3": summarize(samples["neon_c"]["s3"]),
            },
            "arm64_neon": {
                "total": summarize(samples["arm64_neon"]["tot"]),
                "stage1": summarize(samples["arm64_neon"]["s1"]),
                "stage2": summarize(samples["arm64_neon"]["s2"]),
                "stage3": summarize(samples["arm64_neon"]["s3"]),
            },
        },
        "speedups": {
            "arm64_vs_python": py_med / arm_med,
            "arm64_vs_scalar_c": sc_med / arm_med,
            "arm64_vs_neon_c": nc_med / arm_med,
            "neon_c_vs_python": py_med / nc_med,
            "scalar_c_vs_python": py_med / sc_med,
            "arm64_evals_per_sec": n_evals / (arm_med / 1e3),
            "neon_c_evals_per_sec": n_evals / (nc_med / 1e3),
        },
        "accuracy_vs_oracle": accuracy,
        "exp_2d_ulp_audit": exp_ulp,
        "empirical_results": unpack_results(v_arm),
    }

    OUT_JSON.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[benchmark] Wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"  Python/NumPy (3 reps)   : {py_med:8.3f} ms")
    print(f"  Matched Scalar-C (15)   : {sc_med:8.3f} ms ({py_med/sc_med:.1f}x vs Py)")
    print(f"  Matched NEON-C (15)     : {nc_med:8.3f} ms ({py_med/nc_med:.1f}x vs Py)")
    print(
        f"  Raw ARM64+NEON (15)     : {arm_med:8.3f} ms "
        f"({py_med/arm_med:.1f}x vs Py | {sc_med/arm_med:.2f}x vs Scalar-C | {nc_med/arm_med:.2f}x vs Matched NEON-C)"
    )
    print(f"  Throughput              : {receipt['speedups']['arm64_evals_per_sec']/1e6:.1f}M multi-horizon ECL evals/sec")
    print(f"  Max rel err vs Oracle   : {accuracy['arm64_neon']['max_rel_error']:.3e}")
    print(
        f"  exp_2d measured max ULP : {exp_ulp['max_ulp_real_portfolio']:.4f} ULP (portfolio), "
        f"{exp_ulp['max_ulp_wide_m600_to_60']:.4f} ULP ([-600, 60])"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
