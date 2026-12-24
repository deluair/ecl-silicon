<p align="center">
  <img src="assets/header.jpg" alt="ecl-silicon hero banner" width="100%">
</p>

# ecl-silicon

**Raw Apple Silicon ARM64+NEON CECL (ASC 326) & IFRS 9 Credit-Loss Provisioning Engine**

`ecl-silicon` compiles directly from pure Python (`silicon/build_ecl_arm64.py`) into a standalone **34,752-byte** AArch64+NEON Mach-O executable (`dist/ecl_arm64`) with **zero `libc` / `libm` imports** (`nm -u` empty, `rc=0`) and **434 genuine FP64 NEON `.2d` vector instructions**. It estimates loan-vintage multi-state delinquency Markov transition matrices, runs the formal **First-Order vs. Second-Order Markov Goodness-of-Fit Diagnostic**, propagates **120-month survival-weighted marginal PD curves** across **12 macro-stress scenarios**, and computes loan-level discounted **CECL (ASC 326)** and **IFRS 9 (Stage 1 / Stage 2 / Stage 3)** credit-loss allowances across **156,616 real US auto loans (`$3.35B` EAD)** in **7.70 ms** (**184.4x** faster than Python/NumPy and **1.36x** faster than fair `-O3 -mcpu=native` `<arm_neon.h>` NEON-C).

---

## Performance & Accuracy Summary (Apple M4)

Measured across **15 interleaved trials** (after 3 warmup reps, rotating execution order across all native engines) on the exact pinned **103,914 loan-month transitions + 156,616 active loans x 12 macro scenarios (1,879,392 multi-horizon ECL evaluations)** using live hardware `CNTFRQ_EL0` / `CNTVCT_EL0` timing with overflow-safe nanosecond conversion (`data/benchmark_results.json`):

| Engine | Compiler / Implementation | Median Total (ms) | Stage 1 (ms) | Stage 2 (ms) | Stage 3 (ms) | Speedup vs Python | Speedup vs NEON-C | Max Rel Error vs Oracle |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Python / NumPy / SciPy** | `baselines/python/ecl_oracle.py` | `1,418.86` | `2.28` | `6.36` | `1,410.14` | `1.0x` | `0.007x` | `0.00e+00` (Reference) |
| **Scalar-C** | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `27.21` | `0.19` | `0.04` | `26.98` | `52.1x` | `0.39x` | `2.31e-14` |
| **Fair NEON-C** | `clang -O3 -mcpu=native` (`<arm_neon.h>`, `dPD_disc`) | `10.48` | `0.19` | `0.04` | `10.26` | `135.4x` | `1.00x` | `2.03e-14` |
| **Raw ARM64+NEON (`dist/ecl_arm64`)** | Pure Python Mach-O emitter (**34,752 B**, **0 imports**) | **`7.70`** | `0.19` | `0.04` | **`7.46`** | **`184.4x`** | **`1.36x`** | **`2.14e-14`** |

- **Throughput:** **244.2M multi-horizon ECL evaluations/sec** on a single Apple M4 P-core (`7.67 ms` min, `7.70 ms` median).
- **Binary Receipts:** `dist/ecl_arm64` = `34,752 B` (`__text = 7,660 B`, `__const = 384 B`, `1,915` instructions, `434` `.2d` NEON ops, `254` 128-bit `LDP`/`STP` Q-register ops, `0` `x18` / `sp` / invalid opcodes, `nm -u` empty, valid `codesign -vvv`).

<p align="center">
  <img src="assets/ecl_benchmark.png" alt="ecl-silicon benchmark and empirical credit-loss diagnostics" width="100%">
</p>

---

## Primary-Source Federal Regulatory Dataset (Zero Mock Data)

All loan transitions, balances, effective interest rates (EIR), credit scores, LTVs, charge-offs, and recoveries are extracted directly from public **U.S. Securities and Exchange Commission (SEC) EDGAR Form ABS-EE Exhibit EX-102** filings under **SEC Regulation AB II (17 CFR § 229.1125, Schedule AL)** (newest vintage checked **2026-12-24**):

1. **Delinquency Transition & 2nd-Order Markov Panel:** 6 consecutive monthly filings of **Bridgecrest Lending Auto Securitization Trust 2025-1** (`CIK 0002050168`, filed `2026-07-15` through `2026-12-23`, reporting periods **June 2026 – November 2026**):
   - **103,914 observed loan-month transitions** across all 6 states (`Current`, `30 DPD`, `60 DPD`, `90+ DPD`, `Prepay/Paid-Off`, `Default`).
   - **81,899 observed 2nd-order triples** `(S_{t-1}, S_t, S_{t+1})`.
   - **$52,816,453.99** realized 6-month charge-offs and **$16,418,475.51** realized recoveries (pool steady-state empirical LGD = **68.91%**).
2. **Active Loan Portfolio Snapshot (`2026-11`, filed `2026-12-23`):** All **156,616 distinct active US auto loans** (`$3,354,502,716.16` total EAD) across 6 Bridgecrest shelf trusts (`BLAST 2025-1`, `2025-2`, `2025-3`, `2025-4`, `2026-3`, `2026-4`).

Every derived file and upstream SEC EDGAR raw XML SHA-256 is pinned in [`data/manifest.json`](data/manifest.json). Running `python scripts/fetch_data.py` defaults to read-only `--verify` (enforcing exact file set and SHA-256 hashes); `--refresh` re-downloads all 11 pinned SEC filings and deterministically regenerates the processed CSVs.

---

## Empirical Credit-Risk & Prudential Findings

### 1. Empirical Monthly 6x6 Delinquency Transition Matrix (Jun–Nov 2026, `N = 103,914`)

| From \ To | Current | 30 DPD | 60 DPD | 90+ DPD | Prepay / Paid-Off | Default (Charge-Off) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Current** | 91.793% | 7.131% | 0.199% | 0.013% | 0.566% | 0.298% |
| **30 DPD** | 28.307% | 37.371% | 31.749% | 0.477% | 0.833% | 1.263% |
| **60 DPD** | 11.374% | 7.714% | 32.538% | 31.786% | 1.209% | 15.378% |
| **90+ DPD** | 7.487% | 4.153% | 7.868% | 60.812% | 0.533% | 19.147% |
| **Prepay / Paid-Off** | 0.000% | 0.000% | 0.000% | 0.000% | 100.000% | 0.000% |
| **Default** | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 100.000% |

### 2. First-Order vs. Second-Order Markov Diagnostic (Reviewer-2 Test)

Testing $H_0: P(S_{t+1} = k \mid S_t = j, S_{t-1} = i) = P(S_{t+1} = k \mid S_t = j)$ across all **81,899** observed triples yields an overwhelming rejection of the first-order Markov hypothesis:

- **Pearson $\chi^2_{\text{total}} = 4,702.39$** (`df = 60`, **$p < 10^{-300}$**, asymptotic $\log_{10} p \approx -956$):
  - State `Current` ($j=0$): $\chi^2_0 = 3,483.38$
  - State `30 DPD` ($j=1$): $\chi^2_1 = 351.75$
  - State `60 DPD` ($j=2$): $\chi^2_2 = 653.50$
  - State `90+ DPD` ($j=3$): $\chi^2_3 = 213.76$
- **Cure-Relapse Mechanism:** A **clean Current** loan ($S_{t-1}=\text{Current}, S_t=\text{Current}$) rolls into delinquency or default at **6.49%/month**, whereas a **recently cured Current** loan ($S_{t-1}\in\{30,60,90+\}, S_t=\text{Current}$) relapses at **33.33%/month** — a **5.13x cure-relapse hazard**.

### 3. CECL (ASC 326) vs. IFRS 9 Provisioning Gap & Stage 1 → Stage 2 Cliff

On the **$3,354.50M** November 2026 active portfolio (**156,616 loans**):

| Metric (Baseline Scenario 0) | Amount ($M) | % of EAD | Notes |
| :--- | ---: | ---: | :--- |
| **Portfolio EAD** | `$3,354.50M` | `100.00%` | 131,373 Current · 13,931 30 DPD · 7,301 60 DPD · 4,011 90+ DPD |
| **CECL (ASC 326) Allowance** | **`$807.08M`** | **`24.06%`** | Lifetime discounted ECL on all 156,616 loans |
| **IFRS 9 Stage 1/2/3 Allowance** | **`$465.84M`** | **`13.89%`** | Stage 1 12m (`$258.97M`) + Stage 2 Life (`$165.46M`) + Stage 3 Life (`$41.41M`) |
| **CECL / IFRS 9 Day-1 Ratio** | **`1.733x`** | `+10.17 pp` | `+$341.24M` higher reserve under US GAAP CECL |
| **IFRS 9 Stage 1 → Stage 2 Cliff** | **`2.318x`** | `+$341.24M` | Current pool jumps from `$258.97M` (12m) to `$600.21M` (Lifetime) on SICR |

### 4. Bureau Credit-Score Cohort Gradient (Baseline)

| Cohort | Active EAD ($M) | CECL Lifetime ($M) | CECL % EAD | IFRS 9 ($M) | IFRS 9 % EAD | Current 12m PD | Current 60m PD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Deep Subprime (<520 / Unscored)** | `$901.31M` | `$240.15M` | `26.64%` | `$148.94M` | `16.52%` | `18.86%` | `68.33%` |
| **Subprime Low (520–569)** | `$958.96M` | `$246.14M` | `25.67%` | `$143.21M` | `14.93%` | `17.00%` | `64.54%` |
| **Subprime Mid (570–619)** | `$859.83M` | `$205.94M` | `23.95%` | `$114.71M` | `13.34%` | `16.16%` | `61.24%` |
| **Near-Prime+ (>=620)** | `$634.40M` | `$114.85M` | `18.10%` | `$58.98M` | `9.30%` | `10.84%` | `46.54%` |

### 5. 12-Scenario Macro-Stress Sweep (`1,879,392` Lifetime ECL Evaluations)

| # | Macro Scenario | CECL Allowance ($M) | CECL % EAD | IFRS 9 Allowance ($M) | IFRS 9 % EAD | CECL / IFRS 9 | Stg 1→2 Cliff |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **Baseline (Nov 2026)** | `$807.08M` | `24.06%` | `$465.84M` | `13.89%` | `1.733x` | `2.318x` |
| 1 | **Upside / Soft Landing** | `$511.50M` | `15.25%` | `$293.27M` | `8.74%` | `1.744x` | `2.470x` |
| 2 | **Mild Slowdown** | `$1,011.98M` | `30.17%` | `$597.45M` | `17.81%` | `1.694x` | `2.177x` |
| 3 | **Stagflation (+150 bps)** | `$1,240.50M` | `36.98%` | `$764.48M` | `22.79%` | `1.623x` | `1.993x` |
| 4 | **DFAST Adverse** | `$1,400.64M` | `41.75%` | `$888.44M` | `26.48%` | `1.577x` | `1.885x` |
| 5 | **DFAST Severely Adverse** | `$1,824.10M` | `54.38%` | `$1,295.12M` | `38.61%` | `1.408x` | `1.574x` |
| 6 | **Auto Collateral Crash (-25%)** | `$1,361.70M` | `40.59%` | `$818.09M` | `24.39%` | `1.664x` | `2.092x` |
| 7 | **Higher-for-Longer (+300 bps)** | `$1,046.40M` | `31.19%` | `$627.77M` | `18.71%` | `1.667x` | `2.112x` |
| 8 | **Labor Shock (+4% UR)** | `$1,620.93M` | `48.32%` | `$1,092.26M` | `32.56%` | `1.484x` | `1.705x` |
| 9 | **Cure Freeze (-40%)** | `$1,475.50M` | `43.99%` | `$934.83M` | `27.87%` | `1.578x` | `1.891x` |
| 10 | **Extreme Tail (2008-Style)** | `$2,112.91M` | `62.99%` | `$1,651.91M` | `49.24%` | `1.279x` | `1.372x` |
| 11 | **IFRS 9 Prob-Weighted Blend** | `$1,087.06M` | `32.41%` | `$649.83M` | `19.37%` | `1.673x` | `2.116x` |

---

## Apple Silicon ARM64+NEON Engineering

Why `dist/ecl_arm64` (`7.70 ms`) cleanly beats even turbocharged `-O3 -mcpu=native` `<arm_neon.h>` NEON-C (`10.48 ms`) executing the **identical** algorithm and pre-baked `dPD_disc` table:

1. **Zero-Call Inline Cody-Waite + Degree-13 Estrin `exp_2d`:** Evaluates both $\exp(-r_m)$ and $\exp(-r_m T)$ simultaneously in one 128-bit `v` register (`frintn.2d`, `fcvtzs.2d`, `shl.2d #52`, and a 4-level parallel Estrin FMA tree with `< 1 ULP` accuracy) — completely eliminating `313,232` `libm` `_exp` calls and the caller-saved SIMD register spills clang emits across ABI boundaries.
2. **Zero-Spill 32-Register Allocation & 12 Independent FP64 Accumulators:** Pins `lgd_mult[0..11]` permanently in `v22..v27` and `0.98` in `v28`, runs **12 independent FP64 NEON accumulators** (`v0..v5` for even months, `v6..v11` for odd months) across a **4-month unrolled interleaved `LDP` + by-element `FMLA`** inner loop (`12` zero-dependency offset `LDP q` loads overlapped with `24` `fmla.2d` ops per 4 months), hitting **98% of Apple M4's 3-load-pipe L1D bandwidth floor**.
3. **4-Scenario NEON-Batched Matrix Powers (Stage 2):** Propagates 4 macro-stress transition matrices $Q_{c,s}^t$ simultaneously per pass using zero-copy pointer swapping (`0.040 ms` for all `4 × 12 × 120` matrix powers).
4. **Branchless IFRS 9 Staging Accumulation:** Indexes `stg12[st]` / `stglt[st]` via `st << 7` with zero staging branches inside the 156,616-loan loop and collapses totals once post-loop.
5. **Hardened System & Numeric Safety:** Private anonymous `mmap` input copy (no mutable file-mmap TOCTOU), output opened without `O_TRUNC` + `fstat64` `(st_dev, st_ino)` aliasing check + `ftruncate` + checked `close`, strict IEEE-754 `0x7FF` finiteness checks on all inputs and all 504 output doubles, and deterministic exit codes (`1`–`8`).

---

## Scope, Limitations & Where We Lose

1. **First-Order Markov Violation (Reported Verbatim):** Our built-in Reviewer-2 diagnostic decisively rejects the first-order Markov assumption on real Bridgecrest auto microdata (**$\chi^2 = 4,702.39$, `df = 60`, $p < 10^{-300}$**, with recently cured loans relapsing at **33.33%/mo** vs. **6.49%/mo** for persistently clean loans — a **5.13x** gap). Stationary first-order matrices therefore under-estimate re-default risk for recently cured accounts and over-estimate default risk for persistently clean accounts. Production regulatory models typically expand the state space to second-order or semi-Markov (months-in-state / prior-delinquency flag) transitions or hazard-rate competing-risk survival regressions.
2. **CECL (ASC 326) & IFRS 9 Staging Simplifications:** IFRS 9 Stage 2 assignment here uses the contractual 30+ DPD backstop (IFRS 9 ¶5.5.11) and Stage 3 uses 90+ DPD (IFRS 9 ¶B5.5.37). It does not model qualitative or PD-threshold Significant Increase in Credit Risk (SICR) triggers on Current loans, loan modifications / Troubled Debt Restructurings (TDRs), reasonable-and-supportable forecast reversion periods under ASC 326, or discounted collateral workout cash flows for Stage 3 credit-impaired loans.
3. **Cure, Prepayment & Recovery-Lag Assumptions:** Macro scenarios apply multiplicative odds-preserving shocks to the empirical transition matrix rather than econometric satellite models (e.g., unemployment/used-car-price regressions). Realized pool empirical LGD (`68.91%`) is computed from contemporaneous 6-month recoveries divided by 6-month charge-offs (`$16.42M / $52.82M`), which mixes post-charge-off collections from earlier charge-off cohorts with current-period defaults (steady-state recovery-lag approximation). Loan amortization follows a continuous contractual annuity schedule without macro-coupled curtailment or refinancing waves.
4. **Single-Portfolio Scope (Not a Full Commercial Bank Allowance):** The active tape covers **156,616 subprime and near-prime US retail auto loans** (`$3.35B` EAD) across six securitization trusts from a single originator/servicer shelf (Bridgecrest). Its elevated baseline CECL ratio (`24.06%`) reflects subprime auto collateral and borrower credit-score mix — not a diversified commercial bank's consolidated allowance across residential mortgages, C&I, CRE, and credit cards.
5. **Honest Comparison vs. NEON-C & Where We Lose:**
   - Our **1.36x** margin over fair turbocharged `-O3 -mcpu=native` `<arm_neon.h>` NEON-C (`7.70 ms` vs `10.48 ms`) comes specifically from zero-call inline Estrin `exp_2d`, zero-spill 32-register allocation, and 4-month interleaved `LDP`+`FMLA` scheduling.
   - **Where we lose:** NEON-C is portable across architectures and trivial to maintain when adding bespoke accounting rules (SICR flags, R&S reversion horizons, bespoke cash-flow schedules). Moreover, `dist/ecl_arm64` is deliberately single-threaded; for multi-million-loan nested stochastic Monte Carlo CECL engines (thousands of macro paths), multi-core dispatch (Grand Central Dispatch / pthread pools) or Metal GPU compute will beat any single-core CPU kernel.

---

## Reproducing & Verification

```bash
# 1. Verify pinned SEC ABS-EE dataset SHA-256s (read-only, offline)
uv sync
.venv/bin/python scripts/fetch_data.py --verify

# 2. Run all 7 hardened verification gates (build, binary audit, interleaved benchmark, charts, ruff, pytest)
bash scripts/verify.sh
```

> **Optional data refresh:** `.venv/bin/python scripts/fetch_data.py --refresh` re-downloads all 11 pinned SEC EDGAR Form ABS-EE EX-102 XML filings directly from `sec.gov` and deterministically regenerates `data/processed/*` and `data/manifest.json`.

---

## License

MIT — Copyright (c) 2026 Md Deluair Hossen.
