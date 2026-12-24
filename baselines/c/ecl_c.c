/*
 * ecl_c.c - Matched Scalar-C reference baseline for CECL (ASC 326) & IFRS 9 Credit-Loss Engine
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -o build/ecl_c baselines/c/ecl_c.c -lm
 *
 * Uses the exact same discounted-PD (dPD_disc) algorithm, workspace zeroing before t0, Stage 2
 * checkpoint extraction, post-loop total reductions, and true probability-weighted IFRS 9
 * expectation (0.20*s1 + 0.50*s0 + 0.20*s4 + 0.10*s5) as NEON-C and raw ARM64.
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

    /* Open output WITHOUT O_TRUNC and check (st_dev, st_ino) aliasing first */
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

    /* Private heap copy of input (no mutable mmap TOCTOU) */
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

    /* Strict finiteness & safe domain validation on all inputs */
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
    static double dPD[4][4][MAX_HORIZON][N_SCENARIOS];
    static double dPD_disc[4][4][MAX_HORIZON][N_SCENARIOS];
    static double pool_cum_pd[4][MAX_HORIZON];
    static double pool_pd_chk[4][10];
    static double coh_pd_chk[4][4][3];
    static double stg12[4][N_SCENARIOS];
    static double stglt[4][N_SCENARIOS];
    static double cohort_ead[4], cohort_ecl_12m[4], cohort_ecl_life[4], cohort_ifrs9[4];
    static double state_ead[4], state_ecl_12m[4], state_ecl_life[4], state_counts[4];

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* ---------------- Stage 1: Transition Counts, P matrices & 2nd-Order Markov Chi2 ---------------- */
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

    /* ---------------- Stage 2: 4 Cohorts x 12 Scenarios x 120m Matrix Powers + Checkpoints ---------------- */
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

    /* ---------------- Stage 3: Matched Discounted-PD Scalar-C DCF ECL Sweep ---------------- */
    double exp_neg_shift[N_SCENARIOS];
    double max_disc = exp(-0.0001);
    double min_shift = rate_shift[0];
    for (int s = 0; s < N_SCENARIOS; s++) {
        exp_neg_shift[s] = exp(-rate_shift[s]);
        if (rate_shift[s] < min_shift) min_shift = rate_shift[s];
    }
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

    for (uint64_t l = 0; l < n_loans; l++) {
        double e0 = ead[l];
        double rm = r_m[l];
        double lg0 = lgd[l];
        uint32_t m = meta[l];
        int T = (int)(m & 0xFFU);
        int st = (int)((m >> 8) & 0xFFU);
        int c = (int)((m >> 16) & 0xFFU);
        int T12 = T < 12 ? T : 12;

        cohort_ead[c] += e0;
        state_ead[st] += e0;
        state_counts[st] += 1.0;

        double exp_neg_rm = exp(-rm);
        double u0 = exp(-rm * (double)T);
        double ead_scale = e0 / (1.0 - u0);

        double acc12[N_SCENARIOS] = {0};
        double acclt[N_SCENARIOS];

        if (__builtin_expect(rm >= safe_rm_floor, 1)) {
            double disc = exp_neg_rm;
            double tail_c = u0 * exp_neg_rm;
            for (int t = 0; t < T12; t++) {
                double alpha = disc - tail_c;
                const double *dp = dPD_disc[c][st][t];
                for (int s = 0; s < N_SCENARIOS; s++) acc12[s] += dp[s] * alpha;
                disc *= exp_neg_rm;
            }
            for (int s = 0; s < N_SCENARIOS; s++) acclt[s] = acc12[s];
            for (int t = T12; t < T; t++) {
                double alpha = disc - tail_c;
                const double *dp = dPD_disc[c][st][t];
                for (int s = 0; s < N_SCENARIOS; s++) acclt[s] += dp[s] * alpha;
                disc *= exp_neg_rm;
            }
        } else {
            double exp_pos_rm = 1.0 / exp_neg_rm;
            double u = u0;
            double d_step[N_SCENARIOS], D[N_SCENARIOS];
            for (int s = 0; s < N_SCENARIOS; s++) {
                double ds = exp_neg_rm * exp_neg_shift[s];
                if (ds > max_disc) ds = max_disc;
                d_step[s] = ds;
                D[s] = ds;
            }
            for (int t = 0; t < T12; t++) {
                double wt = 1.0 - u;
                const double *dp = dPD[c][st][t];
                for (int s = 0; s < N_SCENARIOS; s++) {
                    acc12[s] += dp[s] * D[s] * wt;
                    D[s] *= d_step[s];
                }
                u *= exp_pos_rm;
            }
            for (int s = 0; s < N_SCENARIOS; s++) acclt[s] = acc12[s];
            for (int t = T12; t < T; t++) {
                double wt = 1.0 - u;
                const double *dp = dPD[c][st][t];
                for (int s = 0; s < N_SCENARIOS; s++) {
                    acclt[s] += dp[s] * D[s] * wt;
                    D[s] *= d_step[s];
                }
                u *= exp_pos_rm;
            }
        }

        double *s12 = stg12[st];
        double *slt = stglt[st];
        for (int s = 0; s < N_SCENARIOS; s++) {
            double lg_s = lg0 * lgd_mult[s];
            if (lg_s > 0.98) lg_s = 0.98;
            double scale = lg_s * ead_scale;
            s12[s] += scale * acc12[s];
            slt[s] += scale * acclt[s];
        }
        double lg_0 = lg0 * lgd_mult[0];
        if (lg_0 > 0.98) lg_0 = 0.98;
        double b12 = lg_0 * ead_scale * acc12[0];
        double blt = lg_0 * ead_scale * acclt[0];
        cohort_ecl_12m[c] += b12;
        cohort_ecl_life[c] += blt;
        cohort_ifrs9[c] += (st == 0) ? b12 : blt;
    }

    /* Post-loop reductions (ONCE, matching NEON-C & ARM64) */
    double total_ead = cohort_ead[0] + cohort_ead[1] + cohort_ead[2] + cohort_ead[3];
    for (int st = 0; st < 4; st++) {
        state_ecl_12m[st] = stg12[st][0];
        state_ecl_life[st] = stglt[st][0];
    }

    double ecl_12m_total[N_SCENARIOS];
    double ecl_life_total[N_SCENARIOS];
    double ifrs9_total[N_SCENARIOS];
    double stage1_12m[N_SCENARIOS];
    double stage1_life[N_SCENARIOS];
    double stage2_life[N_SCENARIOS];
    double stage3_life[N_SCENARIOS];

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

    /* Assemble 4096-byte ECLO output */
    uint8_t outbuf[OUT_BYTES];
    memset(outbuf, 0, sizeof(outbuf));

    uint32_t omagic = MAGIC_ECLO, over = 1;
    uint64_t ticks_tot = t3 - t0;
    uint64_t ticks_s1 = t1 - t0;
    uint64_t ticks_s2 = t2 - t1;
    uint64_t ticks_s3 = t3 - t2;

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

    /* Output finiteness AND non-negativity guard across all 504 output doubles */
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
