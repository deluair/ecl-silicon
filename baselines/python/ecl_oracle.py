#!/usr/bin/env python3
"""Independent Python/NumPy/SciPy reference oracle for CECL (ASC 326) & IFRS 9 ECL Engine.

Reads the canonical ECL1 binary input tape, computes all Stage 1 (Markov transition estimator &
1st-vs-2nd order Markov chi-squared test), Stage 2 (12-scenario x 4-cohort multi-horizon P^t
marginal PD curves), and Stage 3 (156,616-loan x 12-scenario amortizing discounted ECL, true
probability-weighted IFRS 9 expectation E[ECL(S)] = 0.20*s1 + 0.50*s0 + 0.20*s4 + 0.10*s5,
and Jensen mean-input comparison ECL(E[S])), and writes the exact 4096-byte ECLO binary output.
"""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as scipy_chi2

MAGIC_ECL1 = 0x314C4345
MAGIC_ECLO = 0x4F4C4345
OUT_BYTES = 4096
CHECKPOINT_HORIZONS = [1, 3, 6, 12, 24, 36, 48, 60, 84, 120]

# True IFRS 9 scenario probability weights: 0.20*Upside(1) + 0.50*Base(0) + 0.20*Adverse(4) + 0.10*Severe(5)
W_BASE = 0.50
W_UPSIDE = 0.20
W_ADVERSE = 0.20
W_SEVERE = 0.10


def align64(n: int) -> int:
    return (n + 63) & ~63


def parse_input(path: Path) -> dict:
    raw = path.read_bytes()
    magic, ver, n_trans, n_loans, n_coh, n_scen, max_h, _flags, total_bytes = struct.unpack_from(
        "<IIQQQQQQQ", raw, 0
    )
    assert magic == MAGIC_ECL1 and ver == 1, f"Bad ECL1 header: {magic:#x} v{ver}"
    assert total_bytes == len(raw), f"Size mismatch: {total_bytes} != {len(raw)}"
    assert n_coh == 4 and n_scen == 12 and max_h == 120

    pd_mult = np.frombuffer(raw, dtype="<f8", count=12, offset=64).copy()
    cure_mult = np.frombuffer(raw, dtype="<f8", count=12, offset=160).copy()
    prepay_mult = np.frombuffer(raw, dtype="<f8", count=12, offset=256).copy()
    lgd_mult = np.frombuffer(raw, dtype="<f8", count=12, offset=352).copy()
    rate_shift = np.frombuffer(raw, dtype="<f8", count=12, offset=448).copy()

    assert np.all(np.isfinite(rate_shift)) and np.all((rate_shift >= -0.5) & (rate_shift <= 5.0))

    off = 64 + 512
    trans = np.frombuffer(raw, dtype=np.uint8, count=n_trans * 4, offset=off).reshape(n_trans, 4).copy()
    off += align64(n_trans * 4)

    loan_d_stride = align64(n_loans * 8)
    ead = np.frombuffer(raw, dtype="<f8", count=n_loans, offset=off).copy()
    off += loan_d_stride
    r_m = np.frombuffer(raw, dtype="<f8", count=n_loans, offset=off).copy()
    off += loan_d_stride
    lgd = np.frombuffer(raw, dtype="<f8", count=n_loans, offset=off).copy()
    off += loan_d_stride
    meta = np.frombuffer(raw, dtype="<u4", count=n_loans, offset=off).copy()

    assert np.all(np.isfinite(r_m)) and np.all((r_m > 0.0) & (r_m <= 5.0))

    rem_term = (meta & 0xFF).astype(np.int32)
    state = ((meta >> 8) & 0xFF).astype(np.int32)
    cohort = ((meta >> 16) & 0xFF).astype(np.int32)

    return {
        "n_trans": n_trans,
        "n_loans": n_loans,
        "pd_mult": pd_mult,
        "cure_mult": cure_mult,
        "prepay_mult": prepay_mult,
        "lgd_mult": lgd_mult,
        "rate_shift": rate_shift,
        "trans": trans,
        "ead": ead,
        "r_m": r_m,
        "lgd": lgd,
        "rem_term": rem_term,
        "state": state,
        "cohort": cohort,
    }


def _prob_weight_slot11(arr: np.ndarray) -> None:
    arr[11] = W_BASE * arr[0] + W_UPSIDE * arr[1] + W_ADVERSE * arr[4] + W_SEVERE * arr[5]


def compute_oracle(data: dict) -> dict:
    t0 = time.perf_counter_ns()

    # ---------------- Stage 1: Transition Counter & 1st-vs-2nd Order Markov Test ----------------
    t_s1_0 = time.perf_counter_ns()
    trans = data["trans"]
    c_arr = trans[:, 0]
    sp_arr = trans[:, 1]
    sc_arr = trans[:, 2]
    sn_arr = trans[:, 3]

    C_pool = np.zeros((4, 6), dtype=np.int64)
    np.add.at(C_pool, (sc_arr, sn_arr), 1)

    C_coh = np.zeros((4, 4, 6), dtype=np.int64)
    np.add.at(C_coh, (c_arr, sc_arr, sn_arr), 1)

    valid_prev = sp_arr < 4
    C2 = np.zeros((4, 4, 6), dtype=np.int64)
    np.add.at(C2, (sp_arr[valid_prev], sc_arr[valid_prev], sn_arr[valid_prev]), 1)

    P_pool = np.eye(6, dtype=np.float64)
    for i in range(4):
        s = C_pool[i].sum()
        if s > 0:
            P_pool[i] = C_pool[i] / float(s)

    P_coh = np.zeros((4, 6, 6), dtype=np.float64)
    for c in range(4):
        P_coh[c] = np.eye(6, dtype=np.float64)
        for i in range(4):
            s = C_coh[c, i].sum()
            if s > 0:
                P_coh[c, i] = C_coh[c, i] / float(s)
            else:
                P_coh[c, i] = P_pool[i]

    # First-order vs Second-order Markov Pearson Chi-Squared test
    chi2_by_state = np.zeros(4, dtype=np.float64)
    for j in range(4):
        obs = C2[:, j, :].astype(np.float64)  # (4, 6)
        row_tot = obs.sum(axis=1, keepdims=True)  # (4, 1)
        col_tot = obs.sum(axis=0, keepdims=True)  # (1, 6)
        grand = float(obs.sum())
        if grand > 0.0:
            exp_cnt = (row_tot @ col_tot) / grand
            mask = exp_cnt > 0.0
            chi2_by_state[j] = float(np.sum(((obs[mask] - exp_cnt[mask]) ** 2) / exp_cnt[mask]))

    chi2_total = float(chi2_by_state.sum())
    chi2_df = 60.0
    n_triples = float(C2.sum())

    # Key empirical 2nd-order delinquency persistence contrasts
    cc_tot = float(C2[0, 0, :].sum())
    cc_bad = float(C2[0, 0, 1] + C2[0, 0, 2] + C2[0, 0, 3] + C2[0, 0, 5])
    p_roll_cc = cc_bad / cc_tot if cc_tot > 0 else 0.0

    dc_tot = float(C2[1:4, 0, :].sum())
    dc_bad = float(C2[1:4, 0, 1].sum() + C2[1:4, 0, 2].sum() + C2[1:4, 0, 3].sum() + C2[1:4, 0, 5].sum())
    p_roll_dc = dc_bad / dc_tot if dc_tot > 0 else 0.0

    c30_tot = float(C2[0, 1, :].sum())
    p_def_30_curr = float(C2[0, 1, 5]) / c30_tot if c30_tot > 0 else 0.0

    d30_tot = float(C2[1:4, 1, :].sum())
    p_def_30_del = float(C2[1:4, 1, 5].sum()) / d30_tot if d30_tot > 0 else 0.0

    t_s1_1 = time.perf_counter_ns()

    # ---------------- Stage 2: 12-Scenario x 4-Cohort Multi-Horizon Matrix Powers ----------------
    t_s2_0 = time.perf_counter_ns()
    pd_mult = data["pd_mult"]
    cure_mult = data["cure_mult"]
    prepay_mult = data["prepay_mult"]
    lgd_mult = data["lgd_mult"]
    rate_shift = data["rate_shift"]

    dPD = np.zeros((4, 4, 120, 12), dtype=np.float64)
    pool_cum_pd = np.zeros((4, 120), dtype=np.float64)
    Q_pool = P_pool[:4, :4]
    d_pool = P_pool[:4, 5]
    Qp = np.eye(4, dtype=np.float64)
    cum = np.zeros(4, dtype=np.float64)
    for t in range(120):
        cum = cum + Qp @ d_pool
        pool_cum_pd[:, t] = cum
        Qp = Qp @ Q_pool

    for c in range(4):
        P_base = P_coh[c]
        for s in range(12):
            P_st = np.eye(6, dtype=np.float64)
            for i in range(4):
                w = np.empty(6, dtype=np.float64)
                for j in range(6):
                    if j == 4:
                        w[j] = P_base[i, j] * prepay_mult[s]
                    elif j < i:
                        w[j] = P_base[i, j] * cure_mult[s]
                    elif j > i:
                        w[j] = P_base[i, j] * pd_mult[s]
                    else:
                        w[j] = P_base[i, j]
                P_st[i] = w / w.sum()
            Q = P_st[:4, :4]
            d_vec = P_st[:4, 5]
            Qt = np.eye(4, dtype=np.float64)
            for t in range(120):
                dPD[c, :, t, s] = Qt @ d_vec
                Qt = Qt @ Q

    pool_pd_chk = np.zeros((4, 10), dtype=np.float64)
    for k, h in enumerate(CHECKPOINT_HORIZONS):
        pool_pd_chk[:, k] = pool_cum_pd[:, h - 1]

    coh_pd_chk = np.zeros((4, 4, 3), dtype=np.float64)
    for c in range(4):
        for st in range(4):
            csum = np.cumsum(dPD[c, st, :, 0])
            coh_pd_chk[c, st, 0] = csum[11]   # 12m
            coh_pd_chk[c, st, 1] = csum[59]   # 60m
            coh_pd_chk[c, st, 2] = csum[119]  # 120m

    t_s2_1 = time.perf_counter_ns()

    # ---------------- Stage 3: 156,616 Loans x 12 Scenarios Multi-Horizon DCF ECL ----------------
    t_s3_0 = time.perf_counter_ns()
    ead = data["ead"]
    r_m = data["r_m"]
    lgd = data["lgd"]
    rem_term = data["rem_term"]
    state = data["state"]
    cohort = data["cohort"]
    n_loans = data["n_loans"]

    ecl_12m_total = np.zeros(12, dtype=np.float64)
    ecl_life_total = np.zeros(12, dtype=np.float64)
    ifrs9_total = np.zeros(12, dtype=np.float64)
    stage1_12m = np.zeros(12, dtype=np.float64)
    stage1_life = np.zeros(12, dtype=np.float64)
    stage2_life = np.zeros(12, dtype=np.float64)
    stage3_life = np.zeros(12, dtype=np.float64)

    cohort_ead = np.zeros(4, dtype=np.float64)
    cohort_ecl_12m = np.zeros(4, dtype=np.float64)
    cohort_ecl_life = np.zeros(4, dtype=np.float64)
    cohort_ifrs9 = np.zeros(4, dtype=np.float64)
    state_ead = np.zeros(4, dtype=np.float64)
    state_ecl_12m = np.zeros(4, dtype=np.float64)
    state_ecl_life = np.zeros(4, dtype=np.float64)
    state_counts = np.zeros(4, dtype=np.float64)

    chunk = 4096
    t_grid = np.arange(1, 121, dtype=np.float64)  # (120,)

    for i0 in range(0, n_loans, chunk):
        i1 = min(n_loans, i0 + chunk)
        e_b = ead[i0:i1]            # (B,)
        r_b = r_m[i0:i1]            # (B,)
        l_b = lgd[i0:i1]            # (B,)
        T_b = rem_term[i0:i1]       # (B,)
        st_b = state[i0:i1]         # (B,)
        c_b = cohort[i0:i1]         # (B,)

        rem_left = T_b[:, None] - t_grid[None, :] + 1.0  # (B, 120)
        mask_life = t_grid[None, :] <= T_b[:, None]       # (B, 120)
        mask_12 = t_grid[None, :] <= np.minimum(12, T_b)[:, None]

        denom = 1.0 - np.exp(-r_b * T_b)                  # (B,)
        ead_scale = e_b / denom                           # (B,)
        ead_t = np.where(mask_life, ead_scale[:, None] * (1.0 - np.exp(-r_b[:, None] * np.maximum(rem_left, 0.0))), 0.0)

        r_ls = np.maximum(0.0001, r_b[:, None] + rate_shift[None, :])
        lgd_ls = np.minimum(0.98, l_b[:, None] * lgd_mult[None, :])  # (B, 12)

        dpd_b = dPD[c_b, st_b]

        ecl12_b = np.empty((i1 - i0, 12), dtype=np.float64)
        ecllt_b = np.empty((i1 - i0, 12), dtype=np.float64)
        for s in range(12):
            disc = np.exp(-r_ls[:, s : s + 1] * t_grid[None, :])  # (B, 120)
            pv_loss = ead_t * disc * dpd_b[:, :, s]               # (B, 120)
            ecl12_b[:, s] = lgd_ls[:, s] * np.sum(np.where(mask_12, pv_loss, 0.0), axis=1)
            ecllt_b[:, s] = lgd_ls[:, s] * np.sum(pv_loss, axis=1)

        ecl_12m_total += ecl12_b.sum(axis=0)
        ecl_life_total += ecllt_b.sum(axis=0)

        m_s1 = st_b == 0
        m_s2 = (st_b == 1) | (st_b == 2)
        m_s3 = st_b == 3

        s1_12 = ecl12_b[m_s1].sum(axis=0)
        s1_lt = ecllt_b[m_s1].sum(axis=0)
        s2_lt = ecllt_b[m_s2].sum(axis=0)
        s3_lt = ecllt_b[m_s3].sum(axis=0)

        stage1_12m += s1_12
        stage1_life += s1_lt
        stage2_life += s2_lt
        stage3_life += s3_lt
        ifrs9_total += s1_12 + s2_lt + s3_lt

        b12 = ecl12_b[:, 0]
        blt = ecllt_b[:, 0]
        bifrs = np.where(m_s1, b12, blt)
        for c in range(4):
            mc = c_b == c
            cohort_ead[c] += float(e_b[mc].sum())
            cohort_ecl_12m[c] += float(b12[mc].sum())
            cohort_ecl_life[c] += float(blt[mc].sum())
            cohort_ifrs9[c] += float(bifrs[mc].sum())
        for st in range(4):
            ms = st_b == st
            state_ead[st] += float(e_b[ms].sum())
            state_ecl_12m[st] += float(b12[ms].sum())
            state_ecl_life[st] += float(blt[ms].sum())
            state_counts[st] += float(ms.sum())

    # Save single-pass ECL(E[S]) from slot 11 for Jensen inequality diagnostic (sec_b[12..14]),
    # then replace slot 11 with the TRUE probability-weighted expectation E[ECL(S)]!
    mean_input_ecl_12m = float(ecl_12m_total[11])
    mean_input_cecl_life = float(ecl_life_total[11])
    mean_input_ifrs9 = float(ifrs9_total[11])

    for arr in (ecl_12m_total, ecl_life_total, ifrs9_total, stage1_12m, stage1_life, stage2_life, stage3_life):
        _prob_weight_slot11(arr)

    t_s3_1 = time.perf_counter_ns()
    t1 = time.perf_counter_ns()

    return {
        "ns_total": t1 - t0,
        "ns_stage1": t_s1_1 - t_s1_0,
        "ns_stage2": t_s2_1 - t_s2_0,
        "ns_stage3": t_s3_1 - t_s3_0,
        "n_trans": data["n_trans"],
        "n_loans": n_loans,
        "P_pool": P_pool,
        "P_coh": P_coh,
        "chi2_by_state": chi2_by_state,
        "chi2_total": chi2_total,
        "chi2_df": chi2_df,
        "chi2_pvalue": float(scipy_chi2.sf(chi2_total, chi2_df)),
        "n_triples": n_triples,
        "p_roll_cc": p_roll_cc,
        "p_roll_dc": p_roll_dc,
        "p_def_30_curr": p_def_30_curr,
        "p_def_30_del": p_def_30_del,
        "total_ead": float(ead.sum()),
        "mean_input_ecl_12m": mean_input_ecl_12m,
        "mean_input_cecl_life": mean_input_cecl_life,
        "mean_input_ifrs9": mean_input_ifrs9,
        "ecl_12m_total": ecl_12m_total,
        "ecl_life_total": ecl_life_total,
        "ifrs9_total": ifrs9_total,
        "stage1_12m": stage1_12m,
        "stage1_life": stage1_life,
        "stage2_life": stage2_life,
        "stage3_life": stage3_life,
        "cohort_ead": cohort_ead,
        "cohort_ecl_12m": cohort_ecl_12m,
        "cohort_ecl_life": cohort_ecl_life,
        "cohort_ifrs9": cohort_ifrs9,
        "state_ead": state_ead,
        "state_ecl_12m": state_ecl_12m,
        "state_ecl_life": state_ecl_life,
        "state_counts": state_counts,
        "pool_pd_chk": pool_pd_chk,
        "coh_pd_chk": coh_pd_chk,
    }


def write_output(res: dict, out_path: Path) -> None:
    buf = bytearray(OUT_BYTES)
    struct.pack_into(
        "<IIQQQQQQQ",
        buf,
        0,
        MAGIC_ECLO,
        1,
        1_000_000_000,  # ns clock frequency for Python oracle
        res["ns_total"],
        res["ns_stage1"],
        res["ns_stage2"],
        res["ns_stage3"],
        res["n_trans"],
        res["n_loans"],
    )
    struct.pack_into("<36d", buf, 64, *res["P_pool"].ravel())
    struct.pack_into("<144d", buf, 352, *res["P_coh"].ravel())
    struct.pack_into(
        "<16d",
        buf,
        1504,
        *res["chi2_by_state"],
        res["chi2_total"],
        res["chi2_df"],
        res["n_triples"],
        res["p_roll_cc"],
        res["p_roll_dc"],
        res["p_def_30_curr"],
        res["p_def_30_del"],
        res["total_ead"],
        res["mean_input_ecl_12m"],
        res["mean_input_cecl_life"],
        res["mean_input_ifrs9"],
        0.0,
    )
    struct.pack_into("<12d", buf, 1632, *res["ecl_12m_total"])
    struct.pack_into("<12d", buf, 1728, *res["ecl_life_total"])
    struct.pack_into("<12d", buf, 1824, *res["ifrs9_total"])
    struct.pack_into("<12d", buf, 1920, *res["stage1_12m"])
    struct.pack_into("<12d", buf, 2016, *res["stage1_life"])
    struct.pack_into("<12d", buf, 2112, *res["stage2_life"])
    struct.pack_into("<12d", buf, 2208, *res["stage3_life"])

    struct.pack_into("<4d", buf, 2304, *res["cohort_ead"])
    struct.pack_into("<4d", buf, 2336, *res["cohort_ecl_12m"])
    struct.pack_into("<4d", buf, 2368, *res["cohort_ecl_life"])
    struct.pack_into("<4d", buf, 2400, *res["cohort_ifrs9"])
    struct.pack_into("<4d", buf, 2432, *res["state_ead"])
    struct.pack_into("<4d", buf, 2464, *res["state_ecl_12m"])
    struct.pack_into("<4d", buf, 2496, *res["state_ecl_life"])
    struct.pack_into("<4d", buf, 2528, *res["state_counts"])

    struct.pack_into("<40d", buf, 2560, *res["pool_pd_chk"].ravel())
    struct.pack_into("<48d", buf, 2880, *res["coh_pd_chk"].ravel())
    out_path.write_bytes(buf)


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.bin> <output.bin>", file=sys.stderr)
        return 1
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    data = parse_input(in_path)
    res = compute_oracle(data)
    write_output(res, out_path)

    ead = res["total_ead"]
    cecl = res["ecl_life_total"][0]
    ifrs9 = res["ifrs9_total"][0]
    cliff = res["stage1_life"][0] / res["stage1_12m"][0]
    pw_cecl = res["ecl_life_total"][11]
    mi_cecl = res["mean_input_cecl_life"]
    print(
        f"Python/NumPy Oracle completed in {res['ns_total']/1e6:.2f} ms "
        f"(S1={res['ns_stage1']/1e6:.2f}ms, S2={res['ns_stage2']/1e6:.2f}ms, S3={res['ns_stage3']/1e6:.2f}ms)"
    )
    print(f"  Portfolio EAD:            ${ead:,.2f} ({res['n_loans']:,} active loans)")
    print(f"  CECL Allowance (s0):      ${cecl:,.2f} ({100*cecl/ead:.2f}% of EAD)")
    print(f"  IFRS 9 Allowance (s0):    ${ifrs9:,.2f} ({100*ifrs9/ead:.2f}% of EAD)")
    print(f"  CECL / IFRS 9 Ratio:      {cecl/ifrs9:.4f}x")
    print(f"  IFRS 9 Stg1->2 Cliff:     {cliff:.4f}x")
    print(f"  True Prob-Weighted CECL:  ${pw_cecl:,.2f} vs Mean-Input ECL(E[S]): ${mi_cecl:,.2f} (diff=${pw_cecl-mi_cecl:+,.2f})")
    print(f"  1st-vs-2nd Markov X2:     {res['chi2_total']:,.2f} (df=60, p={res['chi2_pvalue']:.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
