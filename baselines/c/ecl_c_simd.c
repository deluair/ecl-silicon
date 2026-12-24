/*
 * ecl_c_simd.c - 100% Matched NEON-C baseline for CECL (ASC 326) & IFRS 9 Credit-Loss Engine
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -o build/ecl_c_simd baselines/c/ecl_c_simd.c -lm
 *
 * Implements the EXACT same optimizations as dist/ecl_arm64:
 *   - Inline two-lane Cody-Waite + degree-13 Estrin exp_2d_neon (range-clamped [-700, 700], zero libm exp in loop)
 *   - 4-scenario NEON-batched Stage 2 matrix powers with zero-copy pointer swap + checkpoint extraction in Stage 2
 *   - 12 independent FP64 NEON accumulators (6 even + 6 odd) with 4-month unrolling + 2-month & 1-month tails
 *   - Branchless staging table accumulation (stg12[st], stglt[st]) + post-loop total reductions
 *   - Workspace zero-initialization before t0, true probability-weighted IFRS 9 slot 11, non-negative finiteness guard
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MAGIC_ECL1 0x314C4345U
#define MAGIC_ECLO 0x4F4C4345U
#define N_COHORTS 4
#define N_SCENARIOS 12
#define MAX_HORIZON 120
#define OUT_BYTES 4096

static inline uint64_t align64(uint64_t n) { return (n + 63ULL) & ~63ULL; }

static inline int is_finite_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\nmrs %0, cntvct_el0" : "=r"(v) : : "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static int read_all(int fd, uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, buf + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static int write_all(int fd, const uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1; /* Guard against 0-byte write infinite loop */
        off += (size_t)w;
    }
    return 0;
}

static inline void prob_weight_slot11(double arr[N_SCENARIOS]) {
    arr[11] = 0.50 * arr[0] + 0.20 * arr[1] + 0.20 * arr[4] + 0.10 * arr[5];
}

#if defined(__aarch64__)
/* Exact port of ARM64 Cody-Waite + degree-13 Estrin two-lane FP64 exp_2d, clamped to [-700, 700]. */
static inline float64x2_t exp_2d_neon(float64x2_t x) {
    x = vmaxq_f64(x, vdupq_n_f64(-700.0));
    x = vminq_f64(x, vdupq_n_f64(700.0));

    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(0x1.62e42feep-1);
    const float64x2_t ln2_lo  = vdupq_n_f64(0x1.a39ef35793c76p-33);
    const int64x2_t bias_1023 = vdupq_n_s64(1023);

    float64x2_t k_f = vrndnq_f64(vmulq_f64(x, inv_ln2));
    int64x2_t k_i = vcvtq_s64_f64(k_f);

    float64x2_t r = vfmsq_f64(vfmsq_f64(x, k_f, ln2_hi), k_f, ln2_lo);
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k_i, bias_1023), 52));

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0), r, vdupq_n_f64(1.0));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(0.5), r, vdupq_n_f64(1.0 / 6.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, vdupq_n_f64(1.0 / 5040.0));

    float64x2_t q0 = vfmaq_f64(p01, r2, p23);
    float64x2_t q1 = vfmaq_f64(p45, r2, p67);

    float64x2_t p89   = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, vdupq_n_f64(1.0 / 362880.0));
    float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, vdupq_n_f64(1.0 / 39916800.0));
    float64x2_t p1213 = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r, vdupq_n_f64(1.0 / 6227020800.0));

    float64x2_t s0 = vfmaq_f64(q0, r4, q1);
    float64x2_t q2 = vfmaq_f64(p89, r2, p1011);
    float64x2_t s1 = vfmaq_f64(q2, r4, p1213);
    float64x2_t poly = vfmaq_f64(s0, r8, s1);

    return vmulq_f64(poly, scale);
}

#define FOUR_MONTH_STEP() do { \
    float64x2_t alpha01 = vsubq_f64(disc01, vtail_c); \
    float64x2_t alpha23 = vsubq_f64(disc23, vtail_c); \
    disc01 = vmulq_f64(disc01, vstep4); \
    disc23 = vmulq_f64(disc23, vstep4); \
    a0 = vfmaq_laneq_f64(a0, vld1q_f64(dp + 0), alpha01, 0); \
    a1 = vfmaq_laneq_f64(a1, vld1q_f64(dp + 2), alpha01, 0); \
    a2 = vfmaq_laneq_f64(a2, vld1q_f64(dp + 4), alpha01, 0); \
    a3 = vfmaq_laneq_f64(a3, vld1q_f64(dp + 6), alpha01, 0); \
    a4 = vfmaq_laneq_f64(a4, vld1q_f64(dp + 8), alpha01, 0); \
    a5 = vfmaq_laneq_f64(a5, vld1q_f64(dp + 10), alpha01, 0); \
    b0 = vfmaq_laneq_f64(b0, vld1q_f64(dp + 12), alpha01, 1); \
    b1 = vfmaq_laneq_f64(b1, vld1q_f64(dp + 14), alpha01, 1); \
    b2 = vfmaq_laneq_f64(b2, vld1q_f64(dp + 16), alpha01, 1); \
    b3 = vfmaq_laneq_f64(b3, vld1q_f64(dp + 18), alpha01, 1); \
    b4 = vfmaq_laneq_f64(b4, vld1q_f64(dp + 20), alpha01, 1); \
    b5 = vfmaq_laneq_f64(b5, vld1q_f64(dp + 22), alpha01, 1); \
    a0 = vfmaq_laneq_f64(a0, vld1q_f64(dp + 24), alpha23, 0); \
    a1 = vfmaq_laneq_f64(a1, vld1q_f64(dp + 26), alpha23, 0); \
    a2 = vfmaq_laneq_f64(a2, vld1q_f64(dp + 28), alpha23, 0); \
    a3 = vfmaq_laneq_f64(a3, vld1q_f64(dp + 30), alpha23, 0); \
    a4 = vfmaq_laneq_f64(a4, vld1q_f64(dp + 32), alpha23, 0); \
    a5 = vfmaq_laneq_f64(a5, vld1q_f64(dp + 34), alpha23, 0); \
    b0 = vfmaq_laneq_f64(b0, vld1q_f64(dp + 36), alpha23, 1); \
    b1 = vfmaq_laneq_f64(b1, vld1q_f64(dp + 38), alpha23, 1); \
    b2 = vfmaq_laneq_f64(b2, vld1q_f64(dp + 40), alpha23, 1); \
    b3 = vfmaq_laneq_f64(b3, vld1q_f64(dp + 42), alpha23, 1); \
    b4 = vfmaq_laneq_f64(b4, vld1q_f64(dp + 44), alpha23, 1); \
    b5 = vfmaq_laneq_f64(b5, vld1q_f64(dp + 46), alpha23, 1); \
    dp += 48; \
} while (0)

#define TWO_MONTH_STEP() do { \
    float64x2_t alpha01 = vsubq_f64(disc01, vtail_c); \
    disc01 = vmulq_f64(disc01, vstep2); \
    a0 = vfmaq_laneq_f64(a0, vld1q_f64(dp + 0), alpha01, 0); \
    a1 = vfmaq_laneq_f64(a1, vld1q_f64(dp + 2), alpha01, 0); \
    a2 = vfmaq_laneq_f64(a2, vld1q_f64(dp + 4), alpha01, 0); \
    a3 = vfmaq_laneq_f64(a3, vld1q_f64(dp + 6), alpha01, 0); \
    a4 = vfmaq_laneq_f64(a4, vld1q_f64(dp + 8), alpha01, 0); \
    a5 = vfmaq_laneq_f64(a5, vld1q_f64(dp + 10), alpha01, 0); \
    b0 = vfmaq_laneq_f64(b0, vld1q_f64(dp + 12), alpha01, 1); \
    b1 = vfmaq_laneq_f64(b1, vld1q_f64(dp + 14), alpha01, 1); \
    b2 = vfmaq_laneq_f64(b2, vld1q_f64(dp + 16), alpha01, 1); \
    b3 = vfmaq_laneq_f64(b3, vld1q_f64(dp + 18), alpha01, 1); \
    b4 = vfmaq_laneq_f64(b4, vld1q_f64(dp + 20), alpha01, 1); \
    b5 = vfmaq_laneq_f64(b5, vld1q_f64(dp + 22), alpha01, 1); \
    dp += 24; \
} while (0)
#endif

int main(int argc, char **argv) {
    if (argc != 3) return 1;

    int fd_in = open(argv[1], O_RDONLY);
    if (fd_in < 0) return 2;

    struct stat st_in;
    if (fstat(fd_in, &st_in) != 0 || !S_ISREG(st_in.st_mode) || st_in.st_size < 576) {
        close(fd_in);
        return 2;
    }
    size_t file_size = (size_t)st_in.st_size;

    int fd_out = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (fd_out < 0) {
        close(fd_in);
        return 6;
    }
    struct stat st_out;
    if (fstat(fd_out, &st_out) != 0) {
        close(fd_in);
        close(fd_out);
        return 6;
    }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(fd_in);
        close(fd_out);
        return 5;
    }

    uint8_t *inbuf = NULL;
    if (posix_memalign((void **)&inbuf, 64, file_size) != 0 || !inbuf) {
        close(fd_in);
        close(fd_out);
        return 8;
    }
    if (read_all(fd_in, inbuf, file_size) != 0) {
        free(inbuf);
        close(fd_in);
        close(fd_out);
        return 2;
    }
    if (close(fd_in) != 0) {
        free(inbuf);
        close(fd_out);
        return 2;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_trans = 0, n_loans = 0, n_coh = 0, n_scen = 0, max_h = 0, flags = 0, exp_bytes = 0;
    memcpy(&magic, inbuf + 0, 4);
    memcpy(&version, inbuf + 4, 4);
    memcpy(&n_trans, inbuf + 8, 8);
    memcpy(&n_loans, inbuf + 16, 8);
    memcpy(&n_coh, inbuf + 24, 8);
    memcpy(&n_scen, inbuf + 32, 8);
    memcpy(&max_h, inbuf + 40, 8);
    memcpy(&flags, inbuf + 48, 8);
    memcpy(&exp_bytes, inbuf + 56, 8);

    if (magic != MAGIC_ECL1 || version != 1 || n_coh != N_COHORTS || n_scen != N_SCENARIOS ||
        max_h != MAX_HORIZON || flags != 0 || n_trans < 1 || n_trans > 10000000ULL ||
        n_loans < 1 || n_loans > 5000000ULL || exp_bytes != file_size) {
        free(inbuf);
        close(fd_out);
        return 3;
    }

    uint64_t trans_stride = align64(n_trans * 4ULL);
    uint64_t loan_d_stride = align64(n_loans * 8ULL);
    uint64_t loan_m_stride = align64(n_loans * 4ULL);
    if (64ULL + 512ULL + trans_stride + 3ULL * loan_d_stride + loan_m_stride != file_size) {
        free(inbuf);
        close(fd_out);
        return 3;
    }

    const double *pd_mult = (const double *)(inbuf + 64);
    const double *cure_mult = (const double *)(inbuf + 160);
    const double *prepay_mult = (const double *)(inbuf + 256);
    const double *lgd_mult = (const double *)(inbuf + 352);
    const double *rate_shift = (const double *)(inbuf + 448);

    const uint8_t *trans = inbuf + 576;
    const double *ead = (const double *)(trans + trans_stride);
    const double *r_m = (const double *)((const uint8_t *)ead + loan_d_stride);
    const double *lgd = (const double *)((const uint8_t *)r_m + loan_d_stride);
    const uint32_t *meta = (const uint32_t *)((const uint8_t *)lgd + loan_d_stride);

    for (int s = 0; s < N_SCENARIOS; s++) {
        if (!is_finite_f64(pd_mult[s]) || !is_finite_f64(cure_mult[s]) ||
            !is_finite_f64(prepay_mult[s]) || !is_finite_f64(lgd_mult[s]) ||
            !is_finite_f64(rate_shift[s])) {
            free(inbuf);
            close(fd_out);
            return 4;
        }
        if (pd_mult[s] <= 0.0 || cure_mult[s] < 0.0 || prepay_mult[s] < 0.0 ||
            lgd_mult[s] <= 0.0 || rate_shift[s] < -0.5 || rate_shift[s] > 5.0) {
            free(inbuf);
            close(fd_out);
            return 3;
        }
    }
    for (uint64_t i = 0; i < n_trans; i++) {
        uint8_t c = trans[4 * i + 0];
        uint8_t sp = trans[4 * i + 1];
        uint8_t sc = trans[4 * i + 2];
        uint8_t sn = trans[4 * i + 3];
        if (c >= 4 || (sp != 255 && sp >= 4) || sc >= 4 || sn >= 6) {
            free(inbuf);
            close(fd_out);
            return 3;
        }
    }
    for (uint64_t l = 0; l < n_loans; l++) {
        if (!is_finite_f64(ead[l]) || !is_finite_f64(r_m[l]) || !is_finite_f64(lgd[l])) {
            free(inbuf);
            close(fd_out);
            return 4;
        }
        uint32_t m = meta[l];
        uint32_t rem = m & 0xFFU;
        uint32_t st = (m >> 8) & 0xFFU;
        uint32_t c = (m >> 16) & 0xFFU;
        if (ead[l] < 0.0 || r_m[l] <= 0.0 || r_m[l] > 5.0 || lgd[l] <= 0.0 || lgd[l] > 1.0 ||
            rem < 1 || rem > MAX_HORIZON || st >= 4 || c >= 4) {
            free(inbuf);
            close(fd_out);
            return 3;
        }
    }

    /* Pre-zero workspace arrays BEFORE t0 (matching ARM64 MAP_PRIV_ANON workspace initialization) */
    static uint64_t C_pool[4][6];
    static uint64_t C_coh[4][4][6];
    static uint64_t C2[4][4][6];
    static double P_pool[6][6];
    static double P_coh[4][6][6];
    static double dPD[4][4][MAX_HORIZON][N_SCENARIOS] __attribute__((aligned(64)));
    static double dPD_disc[4][4][MAX_HORIZON][N_SCENARIOS] __attribute__((aligned(64)));
    static double pool_cum_pd[4][MAX_HORIZON];
    static double pool_pd_chk[4][10];
    static double coh_pd_chk[4][4][3];
    static double stg12[4][16] __attribute__((aligned(64)));
    static double stglt[4][16] __attribute__((aligned(64)));
    static double cohort_ead[4], cohort_ecl_12m[4], cohort_ecl_life[4], cohort_ifrs9[4];
    static double state_ead[4], state_ecl_12m[4], state_ecl_life[4], state_counts[4];

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* ---------------- Stage 1: Streaming Transition Counter & 2nd-Order Markov Chi2 ---------------- */
    for (uint64_t i = 0; i < n_trans; i++) {
        uint8_t c = trans[4 * i + 0];
        uint8_t sp = trans[4 * i + 1];
        uint8_t sc = trans[4 * i + 2];
        uint8_t sn = trans[4 * i + 3];
        C_pool[sc][sn]++;
        C_coh[c][sc][sn]++;
        if (sp < 4) C2[sp][sc][sn]++;
    }

    P_pool[4][4] = 1.0;
    P_pool[5][5] = 1.0;
    for (int i = 0; i < 4; i++) {
        uint64_t s = 0;
        for (int j = 0; j < 6; j++) s += C_pool[i][j];
        double inv = s > 0 ? 1.0 / (double)s : 0.0;
        for (int j = 0; j < 6; j++) P_pool[i][j] = (double)C_pool[i][j] * inv;
    }

    for (int c = 0; c < 4; c++) {
        P_coh[c][4][4] = 1.0;
        P_coh[c][5][5] = 1.0;
        for (int i = 0; i < 4; i++) {
            uint64_t s = 0;
            for (int j = 0; j < 6; j++) s += C_coh[c][i][j];
            if (s > 0) {
                double inv = 1.0 / (double)s;
                for (int j = 0; j < 6; j++) P_coh[c][i][j] = (double)C_coh[c][i][j] * inv;
            } else {
                for (int j = 0; j < 6; j++) P_coh[c][i][j] = P_pool[i][j];
            }
        }
    }

    double chi2_by_state[4] = {0, 0, 0, 0};
    double n_triples = 0.0;
    for (int j = 0; j < 4; j++) {
        double row_tot[4] = {0, 0, 0, 0};
        double col_tot[6] = {0, 0, 0, 0, 0, 0};
        double grand = 0.0;
        for (int i = 0; i < 4; i++) {
            for (int k = 0; k < 6; k++) {
                double o = (double)C2[i][j][k];
                row_tot[i] += o;
                col_tot[k] += o;
                grand += o;
            }
        }
        n_triples += grand;
        if (grand > 0.0) {
            double inv_g = 1.0 / grand;
            double acc = 0.0;
            for (int i = 0; i < 4; i++) {
                for (int k = 0; k < 6; k++) {
                    double e = row_tot[i] * col_tot[k] * inv_g;
                    if (e > 0.0) {
                        double diff = (double)C2[i][j][k] - e;
                        acc += (diff * diff) / e;
                    }
                }
            }
            chi2_by_state[j] = acc;
        }
    }
    double chi2_total = chi2_by_state[0] + chi2_by_state[1] + chi2_by_state[2] + chi2_by_state[3];

    double cc_tot = 0.0, dc_tot = 0.0, c30_tot = 0.0, d30_tot = 0.0;
    for (int k = 0; k < 6; k++) {
        cc_tot += (double)C2[0][0][k];
        c30_tot += (double)C2[0][1][k];
        for (int p = 1; p < 4; p++) {
            dc_tot += (double)C2[p][0][k];
            d30_tot += (double)C2[p][1][k];
        }
    }
    double cc_bad = (double)(C2[0][0][1] + C2[0][0][2] + C2[0][0][3] + C2[0][0][5]);
    double dc_bad = 0.0, d30_def = 0.0;
    for (int p = 1; p < 4; p++) {
        dc_bad += (double)(C2[p][0][1] + C2[p][0][2] + C2[p][0][3] + C2[p][0][5]);
        d30_def += (double)C2[p][1][5];
    }
    double p_roll_cc = cc_tot > 0.0 ? cc_bad / cc_tot : 0.0;
    double p_roll_dc = dc_tot > 0.0 ? dc_bad / dc_tot : 0.0;
    double p_def_30_curr = c30_tot > 0.0 ? (double)C2[0][1][5] / c30_tot : 0.0;
    double p_def_30_del = d30_tot > 0.0 ? d30_def / d30_tot : 0.0;

    uint64_t t1 = read_cntvct();

    /* ---------------- Stage 2: 4-Scenario Batched NEON Matrix Powers + Checkpoints ---------------- */
    {
        double Qt[4][4], Qn[4][4], cum[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) Qt[i][j] = (i == j) ? 1.0 : 0.0;
        for (int t = 0; t < MAX_HORIZON; t++) {
            for (int i = 0; i < 4; i++) {
                double d = 0.0;
                for (int u = 0; u < 4; u++) d += Qt[i][u] * P_pool[u][5];
                cum[i] += d;
                pool_cum_pd[i][t] = cum[i];
            }
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    double acc = 0.0;
                    for (int u = 0; u < 4; u++) acc += Qt[i][u] * P_pool[u][j];
                    Qn[i][j] = acc;
                }
            }
            memcpy(Qt, Qn, sizeof(Qt));
        }
    }

    static const int chk_h[10] = {1, 3, 6, 12, 24, 36, 48, 60, 84, 120};
    for (int st = 0; st < 4; st++)
        for (int k = 0; k < 10; k++)
            pool_pd_chk[st][k] = pool_cum_pd[st][chk_h[k] - 1];

#if defined(__aarch64__)
    for (int c = 0; c < 4; c++) {
        for (int g = 0; g < 3; g++) {
            double Q_bat[4][4][4] __attribute__((aligned(64)));
            double d_bat[4][4] __attribute__((aligned(64)));
            double bufA[4][4][4] __attribute__((aligned(64)));
            double bufB[4][4][4] __attribute__((aligned(64)));

            for (int si = 0; si < 4; si++) {
                int s = 4 * g + si;
                for (int i = 0; i < 4; i++) {
                    double w[6], sum = 0.0;
                    for (int j = 0; j < 6; j++) {
                        double p = P_coh[c][i][j];
                        if (j == 4) w[j] = p * prepay_mult[s];
                        else if (j < i) w[j] = p * cure_mult[s];
                        else if (j > i) w[j] = p * pd_mult[s];
                        else w[j] = p;
                        sum += w[j];
                    }
                    double inv = 1.0 / sum;
                    for (int j = 0; j < 4; j++) Q_bat[i][j][si] = w[j] * inv;
                    d_bat[i][si] = w[5] * inv;
                }
            }
            memset(bufA, 0, sizeof(bufA));
            for (int i = 0; i < 4; i++)
                for (int si = 0; si < 4; si++) bufA[i][i][si] = 1.0;

            double (*Qt)[4][4] = bufA;
            double (*Qn)[4][4] = bufB;

            float64x2_t db00 = vld1q_f64(&d_bat[0][0]), db01 = vld1q_f64(&d_bat[0][2]);
            float64x2_t db10 = vld1q_f64(&d_bat[1][0]), db11 = vld1q_f64(&d_bat[1][2]);
            float64x2_t db20 = vld1q_f64(&d_bat[2][0]), db21 = vld1q_f64(&d_bat[2][2]);
            float64x2_t db30 = vld1q_f64(&d_bat[3][0]), db31 = vld1q_f64(&d_bat[3][2]);

            for (int t = 0; t < MAX_HORIZON; t++) {
                for (int i = 0; i < 4; i++) {
                    float64x2_t v0 = vmulq_f64(vld1q_f64(&Qt[i][0][0]), db00);
                    float64x2_t v1 = vmulq_f64(vld1q_f64(&Qt[i][0][2]), db01);
                    v0 = vfmaq_f64(v0, vld1q_f64(&Qt[i][1][0]), db10);
                    v1 = vfmaq_f64(v1, vld1q_f64(&Qt[i][1][2]), db11);
                    v0 = vfmaq_f64(v0, vld1q_f64(&Qt[i][2][0]), db20);
                    v1 = vfmaq_f64(v1, vld1q_f64(&Qt[i][2][2]), db21);
                    v0 = vfmaq_f64(v0, vld1q_f64(&Qt[i][3][0]), db30);
                    v1 = vfmaq_f64(v1, vld1q_f64(&Qt[i][3][2]), db31);
                    vst1q_f64(&dPD[c][i][t][4 * g + 0], v0);
                    vst1q_f64(&dPD[c][i][t][4 * g + 2], v1);
                }
                for (int i = 0; i < 4; i++) {
                    float64x2_t r00 = vld1q_f64(&Qt[i][0][0]), r01 = vld1q_f64(&Qt[i][0][2]);
                    float64x2_t r10 = vld1q_f64(&Qt[i][1][0]), r11 = vld1q_f64(&Qt[i][1][2]);
                    float64x2_t r20 = vld1q_f64(&Qt[i][2][0]), r21 = vld1q_f64(&Qt[i][2][2]);
                    float64x2_t r30 = vld1q_f64(&Qt[i][3][0]), r31 = vld1q_f64(&Qt[i][3][2]);
                    for (int j = 0; j < 4; j++) {
                        float64x2_t a0 = vmulq_f64(r00, vld1q_f64(&Q_bat[0][j][0]));
                        float64x2_t a1 = vmulq_f64(r01, vld1q_f64(&Q_bat[0][j][2]));
                        a0 = vfmaq_f64(a0, r10, vld1q_f64(&Q_bat[1][j][0]));
                        a1 = vfmaq_f64(a1, r11, vld1q_f64(&Q_bat[1][j][2]));
                        a0 = vfmaq_f64(a0, r20, vld1q_f64(&Q_bat[2][j][0]));
                        a1 = vfmaq_f64(a1, r21, vld1q_f64(&Q_bat[2][j][2]));
                        a0 = vfmaq_f64(a0, r30, vld1q_f64(&Q_bat[3][j][0]));
                        a1 = vfmaq_f64(a1, r31, vld1q_f64(&Q_bat[3][j][2]));
                        vst1q_f64(&Qn[i][j][0], a0);
                        vst1q_f64(&Qn[i][j][2], a1);
                    }
                }
                double (*tmp)[4][4] = Qt; Qt = Qn; Qn = tmp;
            }
        }
    }
#else
    for (int c = 0; c < 4; c++) {
        for (int s = 0; s < N_SCENARIOS; s++) {
            double Q[4][4], d_vec[4];
            for (int i = 0; i < 4; i++) {
                double w[6], sum = 0.0;
                for (int j = 0; j < 6; j++) {
                    double p = P_coh[c][i][j];
                    if (j == 4) w[j] = p * prepay_mult[s];
                    else if (j < i) w[j] = p * cure_mult[s];
                    else if (j > i) w[j] = p * pd_mult[s];
                    else w[j] = p;
                    sum += w[j];
                }
                double inv = 1.0 / sum;
                for (int j = 0; j < 4; j++) Q[i][j] = w[j] * inv;
                d_vec[i] = w[5] * inv;
            }
            double Qt[4][4], Qn[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) Qt[i][j] = (i == j) ? 1.0 : 0.0;
            for (int t = 0; t < MAX_HORIZON; t++) {
                for (int i = 0; i < 4; i++) {
                    double v = 0.0;
                    for (int u = 0; u < 4; u++) v += Qt[i][u] * d_vec[u];
                    dPD[c][i][t][s] = v;
                }
                for (int i = 0; i < 4; i++) {
                    for (int j = 0; j < 4; j++) {
                        double acc = 0.0;
                        for (int u = 0; u < 4; u++) acc += Qt[i][u] * Q[u][j];
                        Qn[i][j] = acc;
                    }
                }
                memcpy(Qt, Qn, sizeof(Qt));
            }
        }
    }
#endif

    for (int c = 0; c < 4; c++) {
        for (int st = 0; st < 4; st++) {
            double csum = 0.0;
            for (int t = 0; t < MAX_HORIZON; t++) {
                csum += dPD[c][st][t][0];
                if (t == 11) coh_pd_chk[c][st][0] = csum;
                if (t == 59) coh_pd_chk[c][st][1] = csum;
                if (t == 119) coh_pd_chk[c][st][2] = csum;
            }
        }
    }

    uint64_t t2 = read_cntvct();

    /* ---------------- Stage 3: 100% Matched 12-Accumulator 4-Month Unrolled NEON DCF Sweep ---------------- */
    double exp_neg_shift[N_SCENARIOS] __attribute__((aligned(64)));
    double max_disc = exp(-0.0001);
    double min_shift = rate_shift[0];
    for (int s = 0; s < N_SCENARIOS; s++) {
        if (rate_shift[s] < min_shift) min_shift = rate_shift[s];
    }
#if defined(__aarch64__)
    for (int p = 0; p < 6; p++) {
        float64x2_t neg_s = vnegq_f64(vld1q_f64(rate_shift + 2 * p));
        vst1q_f64(exp_neg_shift + 2 * p, exp_2d_neon(neg_s));
    }
#else
    for (int s = 0; s < N_SCENARIOS; s++) exp_neg_shift[s] = exp(-rate_shift[s]);
#endif
    double safe_rm_floor = 0.0001 - min_shift;

    {
        double shift_pow[N_SCENARIOS];
        for (int s = 0; s < N_SCENARIOS; s++) shift_pow[s] = exp_neg_shift[s];
        for (int t = 0; t < MAX_HORIZON; t++) {
            for (int c = 0; c < 4; c++) {
                for (int st = 0; st < 4; st++) {
                    for (int s = 0; s < N_SCENARIOS; s++) {
                        dPD_disc[c][st][t][s] = dPD[c][st][t][s] * shift_pow[s];
                    }
                }
            }
            for (int s = 0; s < N_SCENARIOS; s++) shift_pow[s] *= exp_neg_shift[s];
        }
    }

#if defined(__aarch64__)
    const float64x2_t es0 = vld1q_f64(exp_neg_shift + 0);
    const float64x2_t es1 = vld1q_f64(exp_neg_shift + 2);
    const float64x2_t es2 = vld1q_f64(exp_neg_shift + 4);
    const float64x2_t es3 = vld1q_f64(exp_neg_shift + 6);
    const float64x2_t es4 = vld1q_f64(exp_neg_shift + 8);
    const float64x2_t es5 = vld1q_f64(exp_neg_shift + 10);

    const float64x2_t lm0 = vld1q_f64(lgd_mult + 0);
    const float64x2_t lm1 = vld1q_f64(lgd_mult + 2);
    const float64x2_t lm2 = vld1q_f64(lgd_mult + 4);
    const float64x2_t lm3 = vld1q_f64(lgd_mult + 6);
    const float64x2_t lm4 = vld1q_f64(lgd_mult + 8);
    const float64x2_t lm5 = vld1q_f64(lgd_mult + 10);

    const float64x2_t vmax_d = vdupq_n_f64(max_disc);
    const float64x2_t vmax_lgd = vdupq_n_f64(0.98);

    for (uint64_t l = 0; l < n_loans; l++) {
        double e0 = ead[l];
        double rm = r_m[l];
        double lg0 = lgd[l];
        uint32_t m = meta[l];
        int T = (int)(m & 0xFFU);
        int st = (int)((m >> 8) & 0xFFU);
        int c = (int)((m >> 16) & 0xFFU);

        cohort_ead[c] += e0;
        state_ead[st] += e0;
        state_counts[st] += 1.0;

        /* Inline two-lane Estrin exp_2d_neon for {-rm, -rm * T} (ZERO libm calls!) */
        float64x2_t exp_arg = vsetq_lane_f64(-rm * (double)T, vdupq_n_f64(-rm), 1);
        float64x2_t exp_res = exp_2d_neon(exp_arg);
        double exp_neg_rm = vgetq_lane_f64(exp_res, 0);
        double u0 = vgetq_lane_f64(exp_res, 1);
        double ead_scale = e0 / (1.0 - u0);

        float64x2_t r12_0, r12_1, r12_2, r12_3, r12_4, r12_5;
        float64x2_t rlt_0, rlt_1, rlt_2, rlt_3, rlt_4, rlt_5;

        if (__builtin_expect(rm >= safe_rm_floor, 1)) {
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
            float64x2_t b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0;

            double e2 = exp_neg_rm * exp_neg_rm;
            double e4 = e2 * e2;
            float64x2_t vstep2 = vdupq_n_f64(e2);
            float64x2_t vstep4 = vdupq_n_f64(e4);
            float64x2_t vtail_c = vdupq_n_f64(u0 * exp_neg_rm);
            float64x2_t disc01 = vsetq_lane_f64(e2, vdupq_n_f64(exp_neg_rm), 1);
            float64x2_t disc23 = vmulq_f64(disc01, vstep2);

            const double *dp = &dPD_disc[c][st][0][0];

            if (__builtin_expect(T >= 12, 1)) {
                /* Phase A: 12 months = 3 x 4-month steps */
                for (int k = 0; k < 3; k++) {
                    FOUR_MONTH_STEP();
                }
                r12_0 = vaddq_f64(a0, b0); r12_1 = vaddq_f64(a1, b1);
                r12_2 = vaddq_f64(a2, b2); r12_3 = vaddq_f64(a3, b3);
                r12_4 = vaddq_f64(a4, b4); r12_5 = vaddq_f64(a5, b5);

                /* Phase B: remaining rem = T - 12 months */
                int rem = T - 12;
                int q4 = rem >> 2;
                for (int k = 0; k < q4; k++) {
                    FOUR_MONTH_STEP();
                }
                if (rem & 2) {
                    TWO_MONTH_STEP();
                }
                if (rem & 1) {
                    float64x2_t alpha01 = vsubq_f64(disc01, vtail_c);
                    a0 = vfmaq_laneq_f64(a0, vld1q_f64(dp + 0), alpha01, 0);
                    a1 = vfmaq_laneq_f64(a1, vld1q_f64(dp + 2), alpha01, 0);
                    a2 = vfmaq_laneq_f64(a2, vld1q_f64(dp + 4), alpha01, 0);
                    a3 = vfmaq_laneq_f64(a3, vld1q_f64(dp + 6), alpha01, 0);
                    a4 = vfmaq_laneq_f64(a4, vld1q_f64(dp + 8), alpha01, 0);
                    a5 = vfmaq_laneq_f64(a5, vld1q_f64(dp + 10), alpha01, 0);
                }
                rlt_0 = vaddq_f64(a0, b0); rlt_1 = vaddq_f64(a1, b1);
                rlt_2 = vaddq_f64(a2, b2); rlt_3 = vaddq_f64(a3, b3);
                rlt_4 = vaddq_f64(a4, b4); rlt_5 = vaddq_f64(a5, b5);
            } else {
                int q2 = T >> 1;
                for (int k = 0; k < q2; k++) {
                    TWO_MONTH_STEP();
                }
                if (T & 1) {
                    float64x2_t alpha01 = vsubq_f64(disc01, vtail_c);
                    a0 = vfmaq_laneq_f64(a0, vld1q_f64(dp + 0), alpha01, 0);
                    a1 = vfmaq_laneq_f64(a1, vld1q_f64(dp + 2), alpha01, 0);
                    a2 = vfmaq_laneq_f64(a2, vld1q_f64(dp + 4), alpha01, 0);
                    a3 = vfmaq_laneq_f64(a3, vld1q_f64(dp + 6), alpha01, 0);
                    a4 = vfmaq_laneq_f64(a4, vld1q_f64(dp + 8), alpha01, 0);
                    a5 = vfmaq_laneq_f64(a5, vld1q_f64(dp + 10), alpha01, 0);
                }
                r12_0 = rlt_0 = vaddq_f64(a0, b0);
                r12_1 = rlt_1 = vaddq_f64(a1, b1);
                r12_2 = rlt_2 = vaddq_f64(a2, b2);
                r12_3 = rlt_3 = vaddq_f64(a3, b3);
                r12_4 = rlt_4 = vaddq_f64(a4, b4);
                r12_5 = rlt_5 = vaddq_f64(a5, b5);
            }
        } else {
            int T12 = T < 12 ? T : 12;
            double exp_pos_rm = 1.0 / exp_neg_rm;
            double u = u0;
            float64x2_t er = vdupq_n_f64(exp_neg_rm);
            float64x2_t d0 = vminq_f64(vmax_d, vmulq_f64(er, es0));
            float64x2_t d1 = vminq_f64(vmax_d, vmulq_f64(er, es1));
            float64x2_t d2 = vminq_f64(vmax_d, vmulq_f64(er, es2));
            float64x2_t d3 = vminq_f64(vmax_d, vmulq_f64(er, es3));
            float64x2_t d4 = vminq_f64(vmax_d, vmulq_f64(er, es4));
            float64x2_t d5 = vminq_f64(vmax_d, vmulq_f64(er, es5));
            float64x2_t D0 = d0, D1 = d1, D2 = d2, D3 = d3, D4 = d4, D5 = d5;
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
            const double *dp = &dPD[c][st][0][0];
            for (int t = 0; t < T12; t++, dp += 12) {
                float64x2_t wt = vdupq_n_f64(1.0 - u);
                a0 = vfmaq_f64(a0, vmulq_f64(vld1q_f64(dp + 0), D0), wt);
                a1 = vfmaq_f64(a1, vmulq_f64(vld1q_f64(dp + 2), D1), wt);
                a2 = vfmaq_f64(a2, vmulq_f64(vld1q_f64(dp + 4), D2), wt);
                a3 = vfmaq_f64(a3, vmulq_f64(vld1q_f64(dp + 6), D3), wt);
                a4 = vfmaq_f64(a4, vmulq_f64(vld1q_f64(dp + 8), D4), wt);
                a5 = vfmaq_f64(a5, vmulq_f64(vld1q_f64(dp + 10), D5), wt);
                D0 = vmulq_f64(D0, d0); D1 = vmulq_f64(D1, d1); D2 = vmulq_f64(D2, d2);
                D3 = vmulq_f64(D3, d3); D4 = vmulq_f64(D4, d4); D5 = vmulq_f64(D5, d5);
                u *= exp_pos_rm;
            }
            r12_0 = a0; r12_1 = a1; r12_2 = a2; r12_3 = a3; r12_4 = a4; r12_5 = a5;
            for (int t = T12; t < T; t++, dp += 12) {
                float64x2_t wt = vdupq_n_f64(1.0 - u);
                a0 = vfmaq_f64(a0, vmulq_f64(vld1q_f64(dp + 0), D0), wt);
                a1 = vfmaq_f64(a1, vmulq_f64(vld1q_f64(dp + 2), D1), wt);
                a2 = vfmaq_f64(a2, vmulq_f64(vld1q_f64(dp + 4), D2), wt);
                a3 = vfmaq_f64(a3, vmulq_f64(vld1q_f64(dp + 6), D3), wt);
                a4 = vfmaq_f64(a4, vmulq_f64(vld1q_f64(dp + 8), D4), wt);
                a5 = vfmaq_f64(a5, vmulq_f64(vld1q_f64(dp + 10), D5), wt);
                D0 = vmulq_f64(D0, d0); D1 = vmulq_f64(D1, d1); D2 = vmulq_f64(D2, d2);
                D3 = vmulq_f64(D3, d3); D4 = vmulq_f64(D4, d4); D5 = vmulq_f64(D5, d5);
                u *= exp_pos_rm;
            }
            rlt_0 = a0; rlt_1 = a1; rlt_2 = a2; rlt_3 = a3; rlt_4 = a4; rlt_5 = a5;
        }

        float64x2_t lgv = vdupq_n_f64(lg0);
        float64x2_t esv = vdupq_n_f64(ead_scale);
        float64x2_t l0 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm0)));
        float64x2_t l1 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm1)));
        float64x2_t l2 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm2)));
        float64x2_t l3 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm3)));
        float64x2_t l4 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm4)));
        float64x2_t l5 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm5)));

        r12_0 = vmulq_f64(r12_0, l0); r12_1 = vmulq_f64(r12_1, l1); r12_2 = vmulq_f64(r12_2, l2);
        r12_3 = vmulq_f64(r12_3, l3); r12_4 = vmulq_f64(r12_4, l4); r12_5 = vmulq_f64(r12_5, l5);
        rlt_0 = vmulq_f64(rlt_0, l0); rlt_1 = vmulq_f64(rlt_1, l1); rlt_2 = vmulq_f64(rlt_2, l2);
        rlt_3 = vmulq_f64(rlt_3, l3); rlt_4 = vmulq_f64(rlt_4, l4); rlt_5 = vmulq_f64(rlt_5, l5);

        /* Branchless staging table accumulation (deferred totals computed post-loop!) */
        double *s12 = stg12[st];
        vst1q_f64(s12 + 0,  vaddq_f64(vld1q_f64(s12 + 0),  r12_0));
        vst1q_f64(s12 + 2,  vaddq_f64(vld1q_f64(s12 + 2),  r12_1));
        vst1q_f64(s12 + 4,  vaddq_f64(vld1q_f64(s12 + 4),  r12_2));
        vst1q_f64(s12 + 6,  vaddq_f64(vld1q_f64(s12 + 6),  r12_3));
        vst1q_f64(s12 + 8,  vaddq_f64(vld1q_f64(s12 + 8),  r12_4));
        vst1q_f64(s12 + 10, vaddq_f64(vld1q_f64(s12 + 10), r12_5));

        double *slt = stglt[st];
        vst1q_f64(slt + 0,  vaddq_f64(vld1q_f64(slt + 0),  rlt_0));
        vst1q_f64(slt + 2,  vaddq_f64(vld1q_f64(slt + 2),  rlt_1));
        vst1q_f64(slt + 4,  vaddq_f64(vld1q_f64(slt + 4),  rlt_2));
        vst1q_f64(slt + 6,  vaddq_f64(vld1q_f64(slt + 6),  rlt_3));
        vst1q_f64(slt + 8,  vaddq_f64(vld1q_f64(slt + 8),  rlt_4));
        vst1q_f64(slt + 10, vaddq_f64(vld1q_f64(slt + 10), rlt_5));

        double s0_12 = vgetq_lane_f64(r12_0, 0);
        double s0_lt = vgetq_lane_f64(rlt_0, 0);
        cohort_ecl_12m[c] += s0_12;
        cohort_ecl_life[c] += s0_lt;
        cohort_ifrs9[c] += (st == 0) ? s0_12 : s0_lt;
    }
#else
    for (uint64_t l = 0; l < n_loans; l++) {
        double e0 = ead[l], rm = r_m[l], lg0 = lgd[l];
        uint32_t m = meta[l];
        int T = (int)(m & 0xFFU), st = (int)((m >> 8) & 0xFFU), c = (int)((m >> 16) & 0xFFU);
        int T12 = T < 12 ? T : 12;
        cohort_ead[c] += e0; state_ead[st] += e0; state_counts[st] += 1.0;
        double exp_neg_rm = exp(-rm), exp_pos_rm = 1.0 / exp_neg_rm, u = exp(-rm * (double)T);
        double ead_scale = e0 / (1.0 - u);
        double d_step[N_SCENARIOS], D[N_SCENARIOS], acc12[N_SCENARIOS], acclt[N_SCENARIOS];
        for (int s = 0; s < N_SCENARIOS; s++) {
            double ds = exp_neg_rm * exp_neg_shift[s];
            if (ds > max_disc) ds = max_disc;
            d_step[s] = ds; D[s] = ds; acc12[s] = 0.0;
        }
        for (int t = 0; t < T12; t++) {
            double et = ead_scale * (1.0 - u);
            for (int s = 0; s < N_SCENARIOS; s++) { acc12[s] += dPD[c][st][t][s] * D[s] * et; D[s] *= d_step[s]; }
            u *= exp_pos_rm;
        }
        for (int s = 0; s < N_SCENARIOS; s++) acclt[s] = acc12[s];
        for (int t = T12; t < T; t++) {
            double et = ead_scale * (1.0 - u);
            for (int s = 0; s < N_SCENARIOS; s++) { acclt[s] += dPD[c][st][t][s] * D[s] * et; D[s] *= d_step[s]; }
            u *= exp_pos_rm;
        }
        for (int s = 0; s < N_SCENARIOS; s++) {
            double lg_s = lg0 * lgd_mult[s]; if (lg_s > 0.98) lg_s = 0.98;
            stg12[st][s] += lg_s * acc12[s];
            stglt[st][s] += lg_s * acclt[s];
        }
        double lg_0 = lg0 * lgd_mult[0]; if (lg_0 > 0.98) lg_0 = 0.98;
        cohort_ecl_12m[c] += lg_0 * acc12[0]; cohort_ecl_life[c] += lg_0 * acclt[0];
        cohort_ifrs9[c] += (st == 0) ? (lg_0 * acc12[0]) : (lg_0 * acclt[0]);
    }
#endif

    /* Post-loop reductions (ONCE, identical to ARM64) */
    double total_ead = cohort_ead[0] + cohort_ead[1] + cohort_ead[2] + cohort_ead[3];
    for (int st = 0; st < 4; st++) {
        state_ecl_12m[st] = stg12[st][0];
        state_ecl_life[st] = stglt[st][0];
    }

    double ecl_12m_total[N_SCENARIOS] __attribute__((aligned(64)));
    double ecl_life_total[N_SCENARIOS] __attribute__((aligned(64)));
    double ifrs9_total[N_SCENARIOS] __attribute__((aligned(64)));
    double stage1_12m[N_SCENARIOS] __attribute__((aligned(64)));
    double stage1_life[N_SCENARIOS] __attribute__((aligned(64)));
    double stage2_life[N_SCENARIOS] __attribute__((aligned(64)));
    double stage3_life[N_SCENARIOS] __attribute__((aligned(64)));

    for (int s = 0; s < N_SCENARIOS; s++) {
        stage1_12m[s] = stg12[0][s];
        stage1_life[s] = stglt[0][s];
        stage2_life[s] = stglt[1][s] + stglt[2][s];
        stage3_life[s] = stglt[3][s];
        ecl_12m_total[s] = stg12[0][s] + stg12[1][s] + stg12[2][s] + stg12[3][s];
        double s23 = stage2_life[s] + stage3_life[s];
        ecl_life_total[s] = stage1_life[s] + s23;
        ifrs9_total[s] = stage1_12m[s] + s23;
    }

    double mean_input_ecl_12m = ecl_12m_total[11];
    double mean_input_cecl_life = ecl_life_total[11];
    double mean_input_ifrs9 = ifrs9_total[11];

    prob_weight_slot11(ecl_12m_total);
    prob_weight_slot11(ecl_life_total);
    prob_weight_slot11(ifrs9_total);
    prob_weight_slot11(stage1_12m);
    prob_weight_slot11(stage1_life);
    prob_weight_slot11(stage2_life);
    prob_weight_slot11(stage3_life);

    uint64_t t3 = read_cntvct();

    uint8_t outbuf[OUT_BYTES];
    memset(outbuf, 0, sizeof(outbuf));

    uint32_t omagic = MAGIC_ECLO, over = 1;
    uint64_t ticks_tot = t3 - t0, ticks_s1 = t1 - t0, ticks_s2 = t2 - t1, ticks_s3 = t3 - t2;
    memcpy(outbuf + 0, &omagic, 4);
    memcpy(outbuf + 4, &over, 4);
    memcpy(outbuf + 8, &freq, 8);
    memcpy(outbuf + 16, &ticks_tot, 8);
    memcpy(outbuf + 24, &ticks_s1, 8);
    memcpy(outbuf + 32, &ticks_s2, 8);
    memcpy(outbuf + 40, &ticks_s3, 8);
    memcpy(outbuf + 48, &n_trans, 8);
    memcpy(outbuf + 56, &n_loans, 8);

    memcpy(outbuf + 64, P_pool, 36 * sizeof(double));
    memcpy(outbuf + 352, P_coh, 144 * sizeof(double));
    double sec_b[16] = {
        chi2_by_state[0], chi2_by_state[1], chi2_by_state[2], chi2_by_state[3],
        chi2_total, 60.0, n_triples,
        p_roll_cc, p_roll_dc, p_def_30_curr, p_def_30_del,
        total_ead, mean_input_ecl_12m, mean_input_cecl_life, mean_input_ifrs9, 0.0
    };
    memcpy(outbuf + 1504, sec_b, sizeof(sec_b));

    memcpy(outbuf + 1632, ecl_12m_total, 12 * sizeof(double));
    memcpy(outbuf + 1728, ecl_life_total, 12 * sizeof(double));
    memcpy(outbuf + 1824, ifrs9_total, 12 * sizeof(double));
    memcpy(outbuf + 1920, stage1_12m, 12 * sizeof(double));
    memcpy(outbuf + 2016, stage1_life, 12 * sizeof(double));
    memcpy(outbuf + 2112, stage2_life, 12 * sizeof(double));
    memcpy(outbuf + 2208, stage3_life, 12 * sizeof(double));

    memcpy(outbuf + 2304, cohort_ead, 4 * sizeof(double));
    memcpy(outbuf + 2336, cohort_ecl_12m, 4 * sizeof(double));
    memcpy(outbuf + 2368, cohort_ecl_life, 4 * sizeof(double));
    memcpy(outbuf + 2400, cohort_ifrs9, 4 * sizeof(double));
    memcpy(outbuf + 2432, state_ead, 4 * sizeof(double));
    memcpy(outbuf + 2464, state_ecl_12m, 4 * sizeof(double));
    memcpy(outbuf + 2496, state_ecl_life, 4 * sizeof(double));
    memcpy(outbuf + 2528, state_counts, 4 * sizeof(double));

    memcpy(outbuf + 2560, pool_pd_chk, sizeof(pool_pd_chk));
    memcpy(outbuf + 2880, coh_pd_chk, sizeof(coh_pd_chk));

    const double *out_dbl = (const double *)(outbuf + 64);
    for (int i = 0; i < (OUT_BYTES - 64) / 8; i++) {
        if (!is_finite_f64(out_dbl[i]) || out_dbl[i] < 0.0) {
            free(inbuf);
            close(fd_out);
            return 7;
        }
    }

    if (ftruncate(fd_out, 0) != 0 || write_all(fd_out, outbuf, OUT_BYTES) != 0) {
        free(inbuf);
        close(fd_out);
        return 6;
    }
    free(inbuf);
    if (close(fd_out) != 0) return 6;
    return 0;
}
