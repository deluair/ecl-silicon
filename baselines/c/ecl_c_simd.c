/*
 * ecl_c_simd.c - Fair, unhandicapped NEON-C baseline for CECL (ASC 326) & IFRS 9 Credit-Loss Engine
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -o build/ecl_c_simd baselines/c/ecl_c_simd.c -lm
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
        off += (size_t)w;
    }
    return 0;
}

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
    close(fd_in);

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
        if (pd_mult[s] <= 0.0 || cure_mult[s] < 0.0 || prepay_mult[s] < 0.0 || lgd_mult[s] <= 0.0) {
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
        if (ead[l] < 0.0 || r_m[l] <= 0.0 || lgd[l] <= 0.0 || lgd[l] > 1.0 ||
            rem < 1 || rem > MAX_HORIZON || st >= 4 || c >= 4) {
            free(inbuf);
            close(fd_out);
            return 3;
        }
    }

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* ---------------- Stage 1: Streaming Transition Counter & 2nd-Order Markov Chi2 ---------------- */
    uint64_t C_pool[4][6];
    uint64_t C_coh[4][4][6];
    uint64_t C2[4][4][6];
    memset(C_pool, 0, sizeof(C_pool));
    memset(C_coh, 0, sizeof(C_coh));
    memset(C2, 0, sizeof(C2));

    for (uint64_t i = 0; i < n_trans; i++) {
        uint8_t c = trans[4 * i + 0];
        uint8_t sp = trans[4 * i + 1];
        uint8_t sc = trans[4 * i + 2];
        uint8_t sn = trans[4 * i + 3];
        C_pool[sc][sn]++;
        C_coh[c][sc][sn]++;
        if (sp < 4) C2[sp][sc][sn]++;
    }

    double P_pool[6][6];
    double P_coh[4][6][6];
    memset(P_pool, 0, sizeof(P_pool));
    P_pool[4][4] = 1.0;
    P_pool[5][5] = 1.0;
    for (int i = 0; i < 4; i++) {
        uint64_t s = 0;
        for (int j = 0; j < 6; j++) s += C_pool[i][j];
        double inv = s > 0 ? 1.0 / (double)s : 0.0;
        for (int j = 0; j < 6; j++) P_pool[i][j] = (double)C_pool[i][j] * inv;
    }

    for (int c = 0; c < 4; c++) {
        memset(P_coh[c], 0, sizeof(P_coh[c]));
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

    /* ---------------- Stage 2: 4-Scenario Batched NEON Matrix Powers ---------------- */
    static double dPD[4][4][MAX_HORIZON][N_SCENARIOS] __attribute__((aligned(64)));
    double pool_cum_pd[4][MAX_HORIZON];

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

    uint64_t t2 = read_cntvct();

    /* ---------------- Stage 3: Fused 12-Scenario NEON DCF ECL Sweep ---------------- */
    double exp_neg_shift[N_SCENARIOS] __attribute__((aligned(64)));
    double max_disc = exp(-0.0001);
    double min_shift = rate_shift[0];
    for (int s = 0; s < N_SCENARIOS; s++) {
        exp_neg_shift[s] = exp(-rate_shift[s]);
        if (rate_shift[s] < min_shift) min_shift = rate_shift[s];
    }
    double safe_rm_floor = 0.0001 - min_shift;

    /* Pre-bake scenario-shift discount factor into dPD_disc[c][st][t][s] = dPD * exp(-shift_s * (t+1)) */
    static double dPD_disc[4][4][MAX_HORIZON][N_SCENARIOS] __attribute__((aligned(64)));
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

    double ecl_12m_total[N_SCENARIOS] __attribute__((aligned(64))) = {0};
    double ecl_life_total[N_SCENARIOS] __attribute__((aligned(64))) = {0};
    double ifrs9_total[N_SCENARIOS] __attribute__((aligned(64))) = {0};
    double stage1_12m[N_SCENARIOS] __attribute__((aligned(64))) = {0};
    double stage1_life[N_SCENARIOS] __attribute__((aligned(64))) = {0};
    double stage2_life[N_SCENARIOS] __attribute__((aligned(64))) = {0};
    double stage3_life[N_SCENARIOS] __attribute__((aligned(64))) = {0};

    double cohort_ead[4] = {0}, cohort_ecl_12m[4] = {0}, cohort_ecl_life[4] = {0}, cohort_ifrs9[4] = {0};
    double state_ead[4] = {0}, state_ecl_12m[4] = {0}, state_ecl_life[4] = {0}, state_counts[4] = {0};
    double total_ead = 0.0;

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
        int T12 = T < 12 ? T : 12;

        total_ead += e0;
        cohort_ead[c] += e0;
        state_ead[st] += e0;
        state_counts[st] += 1.0;

        double exp_neg_rm = exp(-rm);
        double u0 = exp(-rm * (double)T);
        double ead_scale = e0 / (1.0 - u0);

        float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
        float64x2_t b0, b1, b2, b3, b4, b5;

        if (__builtin_expect(rm >= safe_rm_floor, 1)) {
            double disc = exp_neg_rm;
            double tail_c = u0 * exp_neg_rm; /* exp(-rm * (T + 1)) */
            const double *dp = &dPD_disc[c][st][0][0];
            for (int t = 0; t < T12; t++, dp += 12) {
                float64x2_t alpha = vdupq_n_f64(disc - tail_c);
                a0 = vfmaq_f64(a0, vld1q_f64(dp + 0), alpha);
                a1 = vfmaq_f64(a1, vld1q_f64(dp + 2), alpha);
                a2 = vfmaq_f64(a2, vld1q_f64(dp + 4), alpha);
                a3 = vfmaq_f64(a3, vld1q_f64(dp + 6), alpha);
                a4 = vfmaq_f64(a4, vld1q_f64(dp + 8), alpha);
                a5 = vfmaq_f64(a5, vld1q_f64(dp + 10), alpha);
                disc *= exp_neg_rm;
            }
            b0 = a0; b1 = a1; b2 = a2; b3 = a3; b4 = a4; b5 = a5;
            for (int t = T12; t < T; t++, dp += 12) {
                float64x2_t alpha = vdupq_n_f64(disc - tail_c);
                b0 = vfmaq_f64(b0, vld1q_f64(dp + 0), alpha);
                b1 = vfmaq_f64(b1, vld1q_f64(dp + 2), alpha);
                b2 = vfmaq_f64(b2, vld1q_f64(dp + 4), alpha);
                b3 = vfmaq_f64(b3, vld1q_f64(dp + 6), alpha);
                b4 = vfmaq_f64(b4, vld1q_f64(dp + 8), alpha);
                b5 = vfmaq_f64(b5, vld1q_f64(dp + 10), alpha);
                disc *= exp_neg_rm;
            }
        } else {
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
            b0 = a0; b1 = a1; b2 = a2; b3 = a3; b4 = a4; b5 = a5;
            for (int t = T12; t < T; t++, dp += 12) {
                float64x2_t wt = vdupq_n_f64(1.0 - u);
                b0 = vfmaq_f64(b0, vmulq_f64(vld1q_f64(dp + 0), D0), wt);
                b1 = vfmaq_f64(b1, vmulq_f64(vld1q_f64(dp + 2), D1), wt);
                b2 = vfmaq_f64(b2, vmulq_f64(vld1q_f64(dp + 4), D2), wt);
                b3 = vfmaq_f64(b3, vmulq_f64(vld1q_f64(dp + 6), D3), wt);
                b4 = vfmaq_f64(b4, vmulq_f64(vld1q_f64(dp + 8), D4), wt);
                b5 = vfmaq_f64(b5, vmulq_f64(vld1q_f64(dp + 10), D5), wt);
                D0 = vmulq_f64(D0, d0); D1 = vmulq_f64(D1, d1); D2 = vmulq_f64(D2, d2);
                D3 = vmulq_f64(D3, d3); D4 = vmulq_f64(D4, d4); D5 = vmulq_f64(D5, d5);
                u *= exp_pos_rm;
            }
        }

        float64x2_t lgv = vdupq_n_f64(lg0);
        float64x2_t esv = vdupq_n_f64(ead_scale);
        float64x2_t l0 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm0)));
        float64x2_t l1 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm1)));
        float64x2_t l2 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm2)));
        float64x2_t l3 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm3)));
        float64x2_t l4 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm4)));
        float64x2_t l5 = vmulq_f64(esv, vminq_f64(vmax_lgd, vmulq_f64(lgv, lm5)));

        a0 = vmulq_f64(a0, l0); a1 = vmulq_f64(a1, l1); a2 = vmulq_f64(a2, l2);
        a3 = vmulq_f64(a3, l3); a4 = vmulq_f64(a4, l4); a5 = vmulq_f64(a5, l5);
        b0 = vmulq_f64(b0, l0); b1 = vmulq_f64(b1, l1); b2 = vmulq_f64(b2, l2);
        b3 = vmulq_f64(b3, l3); b4 = vmulq_f64(b4, l4); b5 = vmulq_f64(b5, l5);

        vst1q_f64(ecl_12m_total + 0, vaddq_f64(vld1q_f64(ecl_12m_total + 0), a0));
        vst1q_f64(ecl_12m_total + 2, vaddq_f64(vld1q_f64(ecl_12m_total + 2), a1));
        vst1q_f64(ecl_12m_total + 4, vaddq_f64(vld1q_f64(ecl_12m_total + 4), a2));
        vst1q_f64(ecl_12m_total + 6, vaddq_f64(vld1q_f64(ecl_12m_total + 6), a3));
        vst1q_f64(ecl_12m_total + 8, vaddq_f64(vld1q_f64(ecl_12m_total + 8), a4));
        vst1q_f64(ecl_12m_total + 10, vaddq_f64(vld1q_f64(ecl_12m_total + 10), a5));

        vst1q_f64(ecl_life_total + 0, vaddq_f64(vld1q_f64(ecl_life_total + 0), b0));
        vst1q_f64(ecl_life_total + 2, vaddq_f64(vld1q_f64(ecl_life_total + 2), b1));
        vst1q_f64(ecl_life_total + 4, vaddq_f64(vld1q_f64(ecl_life_total + 4), b2));
        vst1q_f64(ecl_life_total + 6, vaddq_f64(vld1q_f64(ecl_life_total + 6), b3));
        vst1q_f64(ecl_life_total + 8, vaddq_f64(vld1q_f64(ecl_life_total + 8), b4));
        vst1q_f64(ecl_life_total + 10, vaddq_f64(vld1q_f64(ecl_life_total + 10), b5));

        if (st == 0) {
            vst1q_f64(stage1_12m + 0, vaddq_f64(vld1q_f64(stage1_12m + 0), a0));
            vst1q_f64(stage1_12m + 2, vaddq_f64(vld1q_f64(stage1_12m + 2), a1));
            vst1q_f64(stage1_12m + 4, vaddq_f64(vld1q_f64(stage1_12m + 4), a2));
            vst1q_f64(stage1_12m + 6, vaddq_f64(vld1q_f64(stage1_12m + 6), a3));
            vst1q_f64(stage1_12m + 8, vaddq_f64(vld1q_f64(stage1_12m + 8), a4));
            vst1q_f64(stage1_12m + 10, vaddq_f64(vld1q_f64(stage1_12m + 10), a5));

            vst1q_f64(stage1_life + 0, vaddq_f64(vld1q_f64(stage1_life + 0), b0));
            vst1q_f64(stage1_life + 2, vaddq_f64(vld1q_f64(stage1_life + 2), b1));
            vst1q_f64(stage1_life + 4, vaddq_f64(vld1q_f64(stage1_life + 4), b2));
            vst1q_f64(stage1_life + 6, vaddq_f64(vld1q_f64(stage1_life + 6), b3));
            vst1q_f64(stage1_life + 8, vaddq_f64(vld1q_f64(stage1_life + 8), b4));
            vst1q_f64(stage1_life + 10, vaddq_f64(vld1q_f64(stage1_life + 10), b5));
        } else if (st == 3) {
            vst1q_f64(stage3_life + 0, vaddq_f64(vld1q_f64(stage3_life + 0), b0));
            vst1q_f64(stage3_life + 2, vaddq_f64(vld1q_f64(stage3_life + 2), b1));
            vst1q_f64(stage3_life + 4, vaddq_f64(vld1q_f64(stage3_life + 4), b2));
            vst1q_f64(stage3_life + 6, vaddq_f64(vld1q_f64(stage3_life + 6), b3));
            vst1q_f64(stage3_life + 8, vaddq_f64(vld1q_f64(stage3_life + 8), b4));
            vst1q_f64(stage3_life + 10, vaddq_f64(vld1q_f64(stage3_life + 10), b5));
        } else {
            vst1q_f64(stage2_life + 0, vaddq_f64(vld1q_f64(stage2_life + 0), b0));
            vst1q_f64(stage2_life + 2, vaddq_f64(vld1q_f64(stage2_life + 2), b1));
            vst1q_f64(stage2_life + 4, vaddq_f64(vld1q_f64(stage2_life + 4), b2));
            vst1q_f64(stage2_life + 6, vaddq_f64(vld1q_f64(stage2_life + 6), b3));
            vst1q_f64(stage2_life + 8, vaddq_f64(vld1q_f64(stage2_life + 8), b4));
            vst1q_f64(stage2_life + 10, vaddq_f64(vld1q_f64(stage2_life + 10), b5));
        }

        double s0_12 = vgetq_lane_f64(a0, 0);
        double s0_lt = vgetq_lane_f64(b0, 0);
        cohort_ecl_12m[c] += s0_12;
        cohort_ecl_life[c] += s0_lt;
        cohort_ifrs9[c] += (st == 0) ? s0_12 : s0_lt;
        state_ecl_12m[st] += s0_12;
        state_ecl_life[st] += s0_lt;
    }
    for (int s = 0; s < N_SCENARIOS; s++) {
        ifrs9_total[s] = stage1_12m[s] + stage2_life[s] + stage3_life[s];
    }
#else
    for (uint64_t l = 0; l < n_loans; l++) {
        double e0 = ead[l], rm = r_m[l], lg0 = lgd[l];
        uint32_t m = meta[l];
        int T = (int)(m & 0xFFU), st = (int)((m >> 8) & 0xFFU), c = (int)((m >> 16) & 0xFFU);
        int T12 = T < 12 ? T : 12;
        total_ead += e0; cohort_ead[c] += e0; state_ead[st] += e0; state_counts[st] += 1.0;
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
            double v12 = lg_s * acc12[s], vlt = lg_s * acclt[s];
            ecl_12m_total[s] += v12; ecl_life_total[s] += vlt;
            if (st == 0) { stage1_12m[s] += v12; stage1_life[s] += vlt; ifrs9_total[s] += v12; }
            else if (st == 3) { stage3_life[s] += vlt; ifrs9_total[s] += vlt; }
            else { stage2_life[s] += vlt; ifrs9_total[s] += vlt; }
        }
        double lg_0 = lg0 * lgd_mult[0]; if (lg_0 > 0.98) lg_0 = 0.98;
        cohort_ecl_12m[c] += lg_0 * acc12[0]; cohort_ecl_life[c] += lg_0 * acclt[0];
        cohort_ifrs9[c] += (st == 0) ? (lg_0 * acc12[0]) : (lg_0 * acclt[0]);
        state_ecl_12m[st] += lg_0 * acc12[0]; state_ecl_life[st] += lg_0 * acclt[0];
    }
#endif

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
        total_ead, 0.0, 0.0, 0.0, 0.0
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

    static const int chk_h[10] = {1, 3, 6, 12, 24, 36, 48, 60, 84, 120};
    double pool_pd_chk[4][10];
    for (int st = 0; st < 4; st++)
        for (int k = 0; k < 10; k++)
            pool_pd_chk[st][k] = pool_cum_pd[st][chk_h[k] - 1];
    memcpy(outbuf + 2560, pool_pd_chk, sizeof(pool_pd_chk));

    double coh_pd_chk[4][4][3];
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
    memcpy(outbuf + 2880, coh_pd_chk, sizeof(coh_pd_chk));

    const double *out_dbl = (const double *)(outbuf + 64);
    for (int i = 0; i < (OUT_BYTES - 64) / 8; i++) {
        if (!is_finite_f64(out_dbl[i])) {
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
