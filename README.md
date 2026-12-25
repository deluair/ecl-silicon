<p align="center">
  <img src="assets/header.jpg" alt="ecl-silicon hero banner" width="100%">
</p>

# ecl-silicon

**Raw Apple Silicon ARM64+NEON CECL (ASC 326) & IFRS 9 Credit-Loss Provisioning Engine**

`ecl-silicon` compiles directly from pure Python (`silicon/build_ecl_arm64.py`) into a standalone **16,752-byte** AArch64+NEON Mach-O executable (`dist/ecl_arm64`) with **zero `libc` / `libm` imports** (`nm -u` empty, `rc=0`) and **494 NEON `.2d` vector instructions** (**446 FP64 arithmetic** + **48 integer/permute/move**). It estimates loan-vintage multi-state delinquency Markov transition matrices, runs the formal **First-Order vs. Second-Order Markov Goodness-of-Fit Diagnostic**, propagates **120-month survival-weighted marginal PD curves** across **11 stylized stress/sensitivity scenarios plus a true probability-weighted IFRS 9 expectation**, and computes loan-level discounted **CECL (ASC 326)** and **IFRS 9 (Stage 1 / Stage 2 / Stage 3, strict `> 30 DPD`)** credit-loss allowances across **156,616 real US auto loans (`$3.35B` EAD)** in **6.68 ms** on Apple M5 Max (**149.2x** faster than Python/NumPy, **1.65x** faster than matched Scalar-C, and **0.999x parity** with a 100%-matched `-O3 -mcpu=native` `<arm_neon.h>` NEON-C implementation while shipping zero runtime library dependencies).

---

## Performance & Accuracy Summary (Apple M5 Max)

Measured across **15 interleaved trials** for all native engines (after 3 warmup reps, rotating execution order across engines) and **3 measured reps** (after 1 warmup rep) for the Python/NumPy/SciPy reference oracle on the exact pinned **103,914 loan-month transitions + 156,616 active loans × 12 scenarios (1,879,392 multi-horizon ECL evaluations)** using live hardware `CNTFRQ_EL0` / `CNTVCT_EL0` timing with overflow-safe nanosecond conversion (`data/benchmark_results.json`).

**Controlled Fairness Protocol:** All three native engines share identical pre-`t0` workspace initialization, identical pre-baked `dPD_disc` discounted-PD formulation, identical Stage 2 checkpoint extraction boundaries, and identical post-loop total reductions. Furthermore, **Matched NEON-C** (`baselines/c/ecl_c_simd.c`) ports the exact inline clamped Cody-Waite + degree-13 Estrin `exp_2d_neon`, 4-scenario Stage 2 matrix batching, 4-month unrolling with 12 FP64 accumulators, and branchless staging tables used by `dist/ecl_arm64`:

| Engine | Compiler / Implementation | Reps | Median Total (ms) | Stage 1 (ms) | Stage 2 (ms) | Stage 3 (ms) | Speedup vs Python | Speedup vs Matched NEON-C | Max Rel Error vs Oracle |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Python / NumPy / SciPy** | `baselines/python/ecl_oracle.py` | `3` | `997.09` | `2.00` | `4.904` | `990.24` | `1.0x` | `0.007x` | `0.00e+00` (Reference) |
| **Matched Scalar-C** | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` (`dPD_disc`) | `15` | `11.02` | `0.16` | `0.040` | `10.82` | `90.5x` | `0.61x` | `2.03e-14` |
| **Matched NEON-C** | `clang -O3 -mcpu=native` (`<arm_neon.h>`, strict IEEE-754) | `15` | `6.68` | `0.15` | `0.034` | `6.49` | `149.3x` | `1.00x` | `1.94e-14` |
| **Raw ARM64+NEON (`dist/ecl_arm64`)** | Pure Python Mach-O emitter (**16,752 B**, **0 imports**) | `15` | **`6.68`** | `0.15` | `0.037` | **`6.50`** | **`149.2x`** | **`0.999x`** | **`1.94e-14`** |

- **Throughput:** **281.2M multi-horizon ECL evaluations/sec** on a single Apple M5 Max P-core (`6.54 ms` min, `6.68 ms` median).
- **Controlled Attribution:** On Apple M4 (prior run), a straightforward NEON-C implementation calling scalar `libm exp()` without 4-month unrolling or post-loop aggregation took `10.48 ms` (`1.35x` slower than `dist/ecl_arm64`'s `7.76 ms`); porting those three optimizations into `baselines/c/ecl_c_simd.c` dropped NEON-C to `7.74 ms` (`0.998x`). Re-measured live on Apple M5 Max (`Darwin 27.3.0`, Apple Clang `21.0.0`), hand-emitted zero-import ARM64 machine code (`6.682 ms`, `16,752 B`) and Apple Clang `-O3 -mcpu=native` (`6.677 ms`, `50,872 B`) hold **`0.999x` (`1.00x`) performance parity**, with **`1.65x` true SIMD speedup** over matched Scalar-C (`11.018 ms`).
- **Binary Receipts:** `dist/ecl_arm64` = `16,752 B` (compact ad-hoc signature on Darwin 27.3.0; `__text = 8,356 B`, `__const = 512 B`, `2,089` decoded instructions = 100% of `__text`, `494` `.2d` NEON ops [`446` FP64 arithmetic + `48` int/perm/move], `280` 128-bit `LDP`/`STP` Q-register ops + `4` `LDR`/`STR` Q ops, `0` `x18`/`sp`/invalid opcodes, `10` verified intentional `str xzr` zero-stores, `nm -u` empty, valid `codesign -vvv`).
- **Measured `exp_2d` Accuracy:** Clamped to `[-700, 700]`; measured worst-case error against 50-digit `Decimal.exp` is **`1.93254 ULP`** (`< 2.0 ULP`) across all `313,232` real portfolio loan inputs (`-r_m`, `-r_m * T`) and **`2.0528 ULP`** across a `20,001`-point grid on `[-600, 60]`.

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Audit Field | Value |
| :--- | :--- |
| **Host / Toolchain** | Apple M5 Max (`Darwin 27.3.0`), Apple Clang `21.0.0` (`-O3 -mcpu=native`, strict IEEE-754) |
| **`arm64_ms`** | `6.682 ms` (median of 15 interleaved trials; min `6.545 ms`; Stage 3 `6.500 ms`) |
| **`fair_c_ms`** | `6.677 ms` (median of 15 interleaved trials; min `6.506 ms`; Stage 3 `6.493 ms`) |
| **`live_ratio` (`fair_c_ms / arm64_ms`)** | **`0.999x`** (`6.6773 / 6.6823`) |
| **`prior_ratio` (Apple M4)** | `0.998x` (`7.7416 ms / 7.7579 ms`) |
| **`handicap_fixed`** | `none` — symmetric disassembly audit confirmed 0 `eor.16b` stalls (`movi.2d #0` throughout), 0 heapsorts, 0 2-branch loops on ARM64; `-mcpu=native` present and 0-diff LLVM alias disambiguation on `restrict` for NEON-C |
| **`c_ffast_math_check`** | `PASS` — zero `-ffast-math`, `-Ofast`, or `-funsafe-math-optimizations`; strict IEEE-754 FP64 parity (`1.94e-14` max rel err vs Python oracle; `1.64e-16` max rel diff ARM64 vs NEON-C, `497/504` bit-identical) |
| **`verdict`** | **PARITY / TIE (`0.999x` live on M5 Max)** — matched strict-IEEE-754 NEON-C matches raw ARM64+NEON; `scripts/verify.sh` 37/37 PASS |

<p align="center">
  <img src="assets/ecl_benchmark.png" alt="ecl-silicon benchmark and empirical credit-loss diagnostics" width="100%">
</p>

---

## Primary-Source Federal Regulatory Dataset (Zero Mock Data)

All loan transitions, balances, reporting-period interest rates, credit scores, LTVs, charge-offs, and recoveries are extracted directly from public **U.S. Securities and Exchange Commission (SEC) EDGAR Form ABS-EE Exhibit EX-102** filings under **SEC Regulation AB II (17 CFR § 229.1125, Schedule AL)** (newest vintage checked **2026-12-24**):

1. **Delinquency Transition & 2nd-Order Markov Panel:** 6 consecutive monthly filings of **Bridgecrest Lending Auto Securitization Trust 2025-1** (`CIK 0002050168`, filed `2026-07-15` through `2026-12-23`, reporting periods **June 2026 – November 2026**):
   - **103,914 observed loan-month transitions** across 6 states (`Current <=30 DPD`, `31–59 DPD`, `60–89 DPD`, `90+ DPD`, `Prepay/Paid-Off`, `Default/Charge-Off`).
   - **81,899 observed 2nd-order triples** `(S_{t-1}, S_t, S_{t+1})`.
   - **Realized 6-month LGD reconciliation:** Signed-net charge-offs = **$52,605,265.38** and signed-net recoveries = **$16,364,750.46** (including `13` negative charge-off adjustments and `59` negative recovery adjustments), giving **signed-net empirical LGD = 68.8914%**. Gross-positive totals (`$52,816,453.99` charge-offs, `$16,418,475.51` recoveries) imply **68.9141%**. After **fixed 0.80/0.20 linear shrinkage** of cohort signed-net LGDs toward the pool signed-net LGD plus LTV scaling (`base_lgd * (0.85 + 0.12 * min(LTV, 2.0))`, clipped to `[0.25, 0.95]`), the **EAD-weighted modeled portfolio LGD is 71.0765%**.
2. **Active Loan Portfolio Snapshot (`2026-11`, filed `2026-12-23`):** All **156,616 distinct active US auto loans** (`$3,354,502,716.16` total EAD) across 6 Bridgecrest shelf trusts (`BLAST 2025-1`, `2025-2`, `2025-3`, `2025-4`, `2026-3`, `2026-4`).

Every derived file under `data/processed/` and all 11 upstream SEC EDGAR raw XML SHA-256s are pinned in [`data/manifest.json`](data/manifest.json). Running `python scripts/fetch_data.py` defaults to fail-closed read-only `--verify` (rejecting any unexpected file, `.bin`, dotfile, symlink, or subdirectory anywhere under `data/` and validating upstream XML pins); `--refresh` verifies upstream XML hashes against the committed pins and fails closed on drift unless `--update-pins` is passed.

---

## Empirical Credit-Risk & Prudential Findings

### 1. Empirical Monthly 6x6 Delinquency Transition Matrix (Jun–Nov 2026, `N = 103,914`, Strict `> 30 DPD`)

| From \ To | Current (`<=30 DPD`) | 31–59 DPD | 60–89 DPD | 90+ DPD | Prepay / Paid-Off | Default (Charge-Off) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Current (`<=30 DPD`)** | 92.025% | 6.690% | 0.403% | 0.015% | 0.566% | 0.302% |
| **31–59 DPD** | 28.687% | 35.966% | 32.681% | 0.507% | 0.851% | 1.308% |
| **60–89 DPD** | 11.799% | 7.289% | 32.538% | 31.786% | 1.209% | 15.378% |
| **90+ DPD** | 7.735% | 3.906% | 7.868% | 60.812% | 0.533% | 19.147% |
| **Prepay / Paid-Off** | 0.000% | 0.000% | 0.000% | 0.000% | 100.000% | 0.000% |
| **Default (Charge-Off)** | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 100.000% |

### 2. First-Order vs. Second-Order Markov Diagnostic (Reviewer-2 Test)

Testing $H_0: P(S_{t+1} = k \mid S_t = j, S_{t-1} = i) = P(S_{t+1} = k \mid S_t = j)$ across all **81,899** pooled-cohort observed triples rejects the first-order Markov hypothesis decisively:

- **Pearson $\chi^2_{\text{total}} = 4,664.87$** (`df = 60`, **$p < 10^{-300}$**, exact asymptotic $\log_{10} p = -946.24$):
  - State `Current` ($j=0$): $\chi^2_0 = 3,404.05$
  - State `31–59 DPD` ($j=1$): $\chi^2_1 = 339.59$
  - State `60–89 DPD` ($j=2$): $\chi^2_2 = 706.98$
  - State `90+ DPD` ($j=3$): $\chi^2_3 = 214.25$
- **Asymptotic & Pooled Qualification:** Across the four $4 \times 6$ contingency tables (`96` total cells), **26/96 expected cells fall below 5** (primarily transitions from Current directly to `90+ DPD` or from deep delinquency to Prepay). While extreme asymptotic tail values ($\log_{10} p = -946.24$) should be treated as nominal under sparse cells and pooled borrower heterogeneity, the primary `Current` block alone ($\chi^2_0 = 3,404.05$) has large cell counts and unambiguous rejection.
- **Cure-Relapse Mechanism:** A **clean Current** loan ($S_{t-1}=\text{Current}, S_t=\text{Current}$) rolls into `>30 DPD` delinquency or charge-off at **6.35%/month** (and directly into charge-off at **0.283%/month**), whereas a **recently cured Current** loan ($S_{t-1}\in\{31\text{–}59, 60\text{–}89, 90+\}, S_t=\text{Current}$) relapses at **32.66%/month** (composite relapse ratio = **5.14x**) and directly into charge-off at **0.794%/month** (default-only relapse ratio = **2.80x**).

### 3. CECL (ASC 326) vs. IFRS 9 Provisioning Gap & Current-Pool Horizon Sensitivity

On the **$3,354.50M** November 2026 active portfolio (**156,616 loans**, strict IFRS 9 §5.5.11 `> 30 DPD` Stage 2 backstop):

| Metric (Baseline Scenario 0, Original Loan EIR) | Amount ($M) | % of EAD | Notes |
| :--- | ---: | ---: | :--- |
| **Portfolio EAD** | `$3,354.50M` | `100.00%` | 132,172 Current (`<=30 DPD`) · 13,132 `31–59 DPD` · 7,301 `60–89 DPD` · 4,011 `90+ DPD` |
| **CECL (ASC 326) Allowance** | **`$808.86M`** | **`24.11%`** | Lifetime discounted ECL on all 156,616 loans |
| **IFRS 9 Stage 1/2/3 Allowance** | **`$465.95M`** | **`13.89%`** | Stage 1 12m (`$264.35M`) + Stage 2 Life (`$160.23M`) + Stage 3 Life (`$41.36M`) |
| **CECL / IFRS 9 Ratio** | **`1.736x`** | `+10.22 pp` | `+$342.91M` higher reserve under US GAAP CECL |
| **Current Pool 12m → Lifetime Cliff** | **`2.297x`** | `+$342.91M` | Full-pool horizon repricing sensitivity: Current pool `$264.35M` (12m) → `$607.26M` (Life) |

### 4. Bureau Credit-Score Cohort Gradient (Baseline)

| Cohort | Active EAD ($M) | CECL Lifetime ($M) | CECL % EAD | IFRS 9 ($M) | IFRS 9 % EAD | Current 12m PD | Current 60m PD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Deep Subprime (<520 / Unscored)** | `$901.31M` | `$240.00M` | `26.63%` | `$148.51M` | `16.48%` | `19.02%` | `68.31%` |
| **Subprime Low (520–569)** | `$958.96M` | `$247.50M` | `25.81%` | `$143.62M` | `14.98%` | `17.30%` | `64.82%` |
| **Subprime Mid (570–619)** | `$859.83M` | `$205.88M` | `23.94%` | `$114.54M` | `13.32%` | `16.38%` | `61.32%` |
| **Near-Prime+ (>=620)** | `$634.40M` | `$115.48M` | `18.20%` | `$59.28M` | `9.34%` | `11.03%` | `46.84%` |

### 5. Stylized Stress Multipliers, Discount-Rate Sensitivity & True Probability-Weighted IFRS 9 (`1,879,392` Evaluations)

All credit stress scenarios (`#0–#6`, `#8–#10`) apply **stylized multiplicative transition and LGD shocks** (not Vasicek single-factor or Federal Reserve DFAST econometric mappings) and discount fixed-rate loans at **original contractual loan EIR (`rate_shift = 0`)** per ASC 326 / IFRS 9 B5.5.44. Scenario `#7` isolates a pure `+300 bps` non-EIR discount-rate sensitivity against Baseline to illustrate why shifting fixed-rate discount rates artificially reduces PV allowances (`-$28.76M` CECL). Scenario `#11` computes the **true probability-weighted IFRS 9 expectation** (`E[ECL] = 0.20*Upside(#1) + 0.50*Baseline(#0) + 0.20*Adverse(#4) + 0.10*Severe(#5)`):

| # | Scenario | CECL Lifetime ($M) | CECL % EAD | IFRS 9 ($M) | IFRS 9 % EAD | CECL / IFRS 9 | Current 12m→Life |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **Baseline (Nov 2026 Observed)** `[w=0.50]` | `$808.86M` | `24.11%` | `$465.95M` | `13.89%` | `1.736x` | `2.297x` |
| 1 | **Stylized Upside (0.80x PD, 0.90x LGD)** `[w=0.20]` | `$512.00M` | `15.26%` | `$293.46M` | `8.75%` | `1.745x` | `2.435x` |
| 2 | **Stylized Mild Stress (1.15x PD, 1.05x LGD)** | `$1,014.98M` | `30.26%` | `$597.49M` | `17.81%` | `1.699x` | `2.165x` |
| 3 | **Stylized Moderate Stress (1.35x PD, 1.10x LGD)** | `$1,259.28M` | `37.54%` | `$769.22M` | `22.93%` | `1.637x` | `2.000x` |
| 4 | **Stylized Adverse Stress (1.50x PD, 1.12x LGD)** `[w=0.20]` | `$1,408.73M` | `42.00%` | `$889.13M` | `26.51%` | `1.584x` | `1.885x` |
| 5 | **Stylized Severe Stress (2.00x PD, 1.20x LGD)** `[w=0.10]` | `$1,835.27M` | `54.71%` | `$1,295.76M` | `38.63%` | `1.416x` | `1.579x` |
| 6 | **Stylized Collateral Stress (1.25x PD, 1.30x LGD)** | `$1,368.48M` | `40.80%` | `$818.85M` | `24.41%` | `1.671x` | `2.085x` |
| 7 | **Discount-Rate Sensitivity (+300 bps, Non-EIR)** | `$780.10M` | `23.26%` | `$457.27M` | `13.63%` | `1.706x` | `2.244x` |
| 8 | **Stylized High-Roll Stress (1.75x PD, 0.70x Cure)** | `$1,624.28M` | `48.42%` | `$1,090.26M` | `32.50%` | `1.490x` | `1.705x` |
| 9 | **Stylized Cure Freeze (1.40x PD, 0.60x Cure)** | `$1,478.43M` | `44.07%` | `$932.77M` | `27.81%` | `1.585x` | `1.889x` |
| 10 | **Stylized Extreme Tail (2.50x PD, 0.50x Cure)** | `$2,127.43M` | `63.42%` | `$1,653.64M` | `49.30%` | `1.287x` | `1.379x` |
| 11 | **IFRS 9 Prob-Weighted `E[ECL]` (20/50/20/10)** | **`$972.10M`** | **`28.98%`** | **`$599.07M`** | **`17.86%`** | `1.623x` | `1.999x` |

**Nonlinearity / Jensen's Inequality Verification (`E[ECL(S)] != ECL(E[S])`):** Plugging the probability-weighted mean multipliers `E[S] = (1.16x PD, 0.955x Cure, 0.96x Prepay, 1.024x LGD)` into a single pass yields `ECL(E[S]) = $578.69M` (IFRS 9) and `$982.78M` (CECL) — diverging from the true probability-weighted expectation `E[ECL(S)]` by **`+$20.38M`** on IFRS 9 (convex short-horizon PD response) and **`-$10.68M`** on CECL Lifetime (concave long-horizon survival saturation and LGD capping).

---

## Apple Silicon ARM64+NEON Engineering

Key engineering properties of the pure-Python-emitted Mach-O binary (`dist/ecl_arm64`, `16,752 B`, `0` imports):

1. **Range-Clamped Inline Cody-Waite + Degree-13 Estrin `exp_2d`:** Evaluates both $\exp(-r_m)$ and $\exp(-r_m T)$ simultaneously in one 128-bit `v` register (`fmax.2d`/`fmin.2d` clamp to `[-700, 700]`, `frintn.2d`, `fcvtzs.2d`, `shl.2d #52`, and a 4-level Estrin FMA tree; measured max error `1.93254 ULP` on real portfolio, `2.0528 ULP` on `[-600, 60]`), eliminating `313,232` `libm` calls.
2. **Low-Spill 32-Register Allocation & 12 Independent FP64 Accumulators:** Permanently pins `lgd_mult[0..11]` in `v22..v27` and `0.98` in `v28`, runs **12 FP64 NEON accumulators** (`v0..v5` even months, `v6..v11` odd months) across a fully unrolled 12-month Phase A (`fmul.2d` initialization, zero loop branch) and 4-month unrolled interleaved `LDP` + by-element `FMLA` Phase B. (Per-loan scalar `ead_scale`, `lg0`, and Phase-A 12m scratch spill once per loan to L1-resident workspace slots.)
3. **4-Scenario NEON-Batched Matrix Powers (Stage 2):** Propagates 4 transition matrices $Q_{c,s}^t$ simultaneously per pass using zero-copy pointer swapping (`0.037 ms` on Apple M5 Max for all `4 × 12 × 120` matrix powers plus checkpoints).
4. **Branchless Staging Table Accumulation & Selection:** Indexes `stg12[st]` / `stglt[st]` via `st << 7` and selects baseline IFRS 9 cohort contributions via `fcsel d18, d0, d6, eq`, collapsing portfolio totals and computing the true probability-weighted Scenario 11 once post-loop.
5. **Hardened System & Numeric Safety (Exact Exit Codes 1–8):** Private anonymous `mmap` input copy (no mutable file-mmap TOCTOU), checked input `close()`, output opened without `O_TRUNC` + `fstat64` `(st_dev, st_ino)` aliasing check + `ftruncate` + zero-byte-guarded `write_all` + checked `close()`, strict domain bounds (`r_m ∈ (0, 5.0]`, `rate_shift ∈ [-0.5, 5.0]`), and IEEE-754 `0x7FF` finiteness + non-negativity (`>= 0.0`) guards on all 504 output doubles.

---

## Scope, Limitations & Accounting Disclosures

1. **First-Order Markov Violation (Reported Verbatim):** Our built-in Reviewer-2 diagnostic rejects the first-order Markov assumption on Bridgecrest auto microdata (**$\chi^2 = 4,664.87$, `df = 60`, nominal $\log_{10} p = -946.24$**, with `26/96` sparse expected cells `< 5`). Recently cured accounts relapse into delinquency/default at **32.66%/mo** vs. **6.35%/mo** for persistently clean accounts (**5.14x** composite; **2.80x** default-only). Stationary first-order chains therefore understate re-default risk for recently cured accounts and overstate risk for persistently clean accounts; production models expand the state space to second-order/semi-Markov or survival-hazard specifications.
2. **Stage 3 (`90+ DPD`) vs. Absorbing Default (`Charge-Off`) Distinction:** Our Markov absorbing default state (`State 5`) is **realized charge-off** (`zeroBalanceCode == 4` or `chargedoffPrincipalAmount > 0`), while IFRS 9 Stage 3 is assigned at **90+ DPD** (`State 3`, IFRS 9 ¶B5.5.37). Consequently, Stage 1 12-month ECL measures 12-month probability of *charge-off* rather than migration to `90+ DPD` (slightly understating strict 90+ DPD 12-month ECL), and Stage 3 (`90+ DPD`) loans retain a `~7.7%/mo` cure rate back to Current rather than `PD = 100%`.
3. **IFRS 9 Staging & Accounting Scope:** Stage 2 uses the strict **`> 30 DPD`** rebuttable presumption (IFRS 9 ¶5.5.11), classifying `799` loans at exactly `30 DPD` in Stage 1 (`<= 30 DPD`). The reported `2.297x` cliff measures full-pool repricing of Current loans from 12-month to Lifetime horizons — not Day-1 origination provisioning or empirical SICR migration. Qualitative/PD-threshold SICR triggers on Current loans, loan modifications to borrowers experiencing financial difficulty (FASB ASU 2022-02), ASC 326 reasonable-and-supportable forecast reversion periods, and discounted collateral workout cash flows are not modeled.
4. **Data Hygiene, EIR, LGD & Single-Trust Extrapolation:**
   - **Data fills/clips (`sec_absee_provenance.json`):** `589` active loans with blank `currentDelinquencyStatus` are mapped to `0 DPD` (Current); `126` past-maturity active loans (`rem_term <= 0`) are assigned a 12-month workout horizon; `26` loans with missing/low `vehicleValueAmount <= $100` are filled at `LTV = 1.25`; `0` loans had missing EIR or remaining term; `26` contractual rates are clipped to `[0.5%, 36%]` and `2,682` LTVs to `[0.30, 2.50]`.
   - **EIR proxy:** Reporting-period contractual interest rates proxy for unverified accounting Effective Interest Rates (EIR), without origination fee/discount amortization.
   - **LGD & recovery lag:** Pool empirical LGD (`68.8914%` signed net; `68.9141%` gross positive) divides contemporaneous 6-month recoveries by 6-month charge-offs (a steady-state recovery-lag approximation that mixes collections from prior charge-off vintages with current charge-offs). Cohort LGDs use fixed `0.80/0.20` shrinkage toward pool LGD plus LTV scaling (`71.0765%` EAD-weighted modeled LGD).
   - **Single-trust extrapolation & prepayment:** Transition probabilities and LGD are estimated on **one trust (`BLAST 2025-1`)** and applied across all **six Bridgecrest trusts** (`BLAST 2025-1..4`, `2026-3..4`). Amortization follows a continuous contractual annuity schedule without macro-coupled prepayment/curtailment waves.
   - **Portfolio scope:** The tape covers **156,616 subprime and near-prime US auto loans** (`$3.35B` EAD) from one originator shelf — not a diversified commercial bank allowance.
5. **Honest Comparison vs. Matched NEON-C & Where We Lose:**
   - Once NEON-C implements the exact same inline clamped `exp_2d`, 4-month unrolling, 12 accumulators, and post-loop aggregation, Clang `-O3 -mcpu=native` (`6.677 ms` on M5 Max) and `dist/ecl_arm64` (`6.682 ms` on M5 Max) achieve **`0.999x` (`1.00x`) performance parity**.
   - **Where we lose:** NEON-C is portable across ISAs and far easier to maintain when adding bespoke regulatory rules (qualitative SICR flags, R&S reversion horizons, custom amortization schedules). Furthermore, `dist/ecl_arm64` is deliberately single-threaded; for multi-million-loan nested stochastic Monte Carlo CECL simulations, multi-core CPU dispatch or Metal GPU compute will beat any single-core kernel.

---

## Reproducing & Verification

```bash
# 1. Verify pinned SEC ABS-EE dataset SHA-256s (fail-closed, read-only, offline)
uv sync
.venv/bin/python scripts/fetch_data.py --verify

# 2. Run all 7 hardened verification gates (build, binary audit, interleaved benchmark, charts, ruff, pytest)
bash scripts/verify.sh
```

> **Optional data refresh:** `.venv/bin/python scripts/fetch_data.py --refresh` downloads/checks all 11 pinned SEC EDGAR Form ABS-EE EX-102 XML filings against committed `data/manifest.json` SHA-256 pins (pass `--update-pins` only for intentional schema updates).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (ecl-silicon):** **No for general production (`0.999×`, statistical tie vs matched NEON-C / LLVM on Apple M5 Max) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Exact parity (`0.999×`, `6.682` vs `6.677 ms` on Apple M5 Max; prior `0.998×` on Apple M4) once matched `exp_2d` + 4-month unrolling are in NEON-C; Rust/C gives the entire `149×` speedup over Python with cross-platform & memory safety. Virtually all of the speedup over scalar C (`1.65×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,752 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`156,616 SEC ABS-EE Auto Loans CECL/IFRS-9 12-Scen Stress`) | **`6.68 ms`** (`0.999×`) | `6.68 ms` (**`1.00×`**) | `11.02 ms` (`1.65×`) | `997.09 ms` (`149.2×` vs Python NumPy/SciPy) |
| **Binary Footprint & Imports** | **`16,752 B`**, `778` NEON/Q ops, **`0` libc/libm imports** | `50,872 B` (`clang`/LLVM; same backend as `rustc`) | `34,296 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT — Copyright (c) 2026 Md Deluair Hossen.
