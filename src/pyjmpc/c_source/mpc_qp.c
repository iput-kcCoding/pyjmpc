/* Primal-dual interior point solvers for small dense quadratic programmes.
 *
 * Derived from quad_mehrotra.c and quad_wright.c of the jMPC Toolbox,
 * Copyright (C) 2009-2023 Jonathan Currie, BSD 3-Clause License. */
#include "mpc_qp.h"

#include <math.h>
#include <string.h>

#define STEP_FACTOR ((real_t)0.9995)
#define FULL_STEP ((real_t)0.999995)
#define STEP_PENALTY ((real_t)0.1)
#define MAX_CENTERING ((real_t)0.99999)
#define MAX_CHOLESKY_FAILURES 2

static real_t max_abs(const real_t *v, int n, real_t best)
{
    int i;
    for (i = 0; i < n; i++)
        if (MPC_FABS(v[i]) > best) best = MPC_FABS(v[i]);
    return best;
}

/* Lower Cholesky factor in place. Returns 0 if the matrix is not positive definite. */
static int cholesky(real_t *M, int n)
{
    int i, j, k;
    for (j = 0; j < n; j++) {
        real_t d = M[j * n + j];
        for (k = 0; k < j; k++) d -= M[j * n + k] * M[j * n + k];
        if (!(d > 0)) return 0;
        d = MPC_SQRT(d);
        M[j * n + j] = d;
        for (i = j + 1; i < n; i++) {
            real_t s = M[i * n + j];
            for (k = 0; k < j; k++) s -= M[i * n + k] * M[j * n + k];
            M[i * n + j] = s / d;
        }
    }
    return 1;
}

static void cholesky_solve(const real_t *L, real_t *x, int n)
{
    int i, k;
    for (i = 0; i < n; i++) {
        real_t s = x[i];
        for (k = 0; k < i; k++) s -= L[i * n + k] * x[k];
        x[i] = s / L[i * n + i];
    }
    for (i = n - 1; i >= 0; i--) {
        real_t s = x[i];
        for (k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

/* M = H + A' diag(weight) A, lower triangle only */
static void form_matrix(const real_t *H, const real_t *A, const real_t *weight, real_t *M,
                        int n, int m)
{
    int i, j, k;
    memcpy(M, H, (size_t)(n * n) * sizeof(real_t));
    for (k = 0; k < m; k++) {
        const real_t *row = A + k * n;
        for (i = 0; i < n; i++) {
            real_t s = weight[k] * row[i];
            if (s == 0) continue;
            for (j = 0; j <= i; j++) M[i * n + j] += s * row[j];
        }
    }
}

/* r = r + sign * A' v */
static void add_transposed(const real_t *A, const real_t *v, real_t sign, real_t *r, int n,
                           int m)
{
    int i, k;
    for (k = 0; k < m; k++)
        for (i = 0; i < n; i++) r[i] += sign * A[k * n + i] * v[k];
}

static real_t step_length(const real_t *dual, const real_t *d_dual, const real_t *slack,
                          const real_t *d_slack, int m)
{
    int i, blocked = 0;
    real_t best = 1, trial;
    for (i = 0; i < m; i++) {
        real_t a = dual[i] + d_dual[i], t = slack[i] + d_slack[i];
        if (a < MPC_EPS) {
            trial = 1 - a / d_dual[i];
            if (trial < best) best = trial;
            blocked = 1;
        }
        if (t < MPC_EPS) {
            trial = 1 - t / d_slack[i];
            if (trial < best) best = trial;
            blocked = 1;
        }
    }
    return blocked ? STEP_FACTOR * best : FULL_STEP;
}

static int interior_point(int n, int m, const real_t *H, const real_t *f, const real_t *A,
                          const real_t *b, real_t *x, real_t *dual, real_t *slack,
                          real_t *work, int warm, real_t tol, int max_iter, int *n_iter,
                          int predictor)
{
    real_t *M = work, *d_x = M + n * n, *r_dual = d_x + n, *rhs = r_dual + n;
    real_t *d_dual = rhs + n, *d_slack = d_dual + m, *weight = d_slack + m;
    real_t *r_primal = weight + m, *scaled = r_primal + m, *extra = scaled + m;
    real_t scale, start, mu = 0, sigma = (real_t)0.1, scaling = 1, alpha, ratio;
    real_t phi = (real_t)1e30, phi1 = (real_t)1e30, phi2, limit = 10 * tol;
    real_t violation = 10, violation1 = 100, violation2, dual_error;
    int i, j, k, iter, failures = 0, status = MPC_MAX_ITERATIONS;
    const int first_check = predictor ? 4 : 6;
#ifdef MPC_SINGLE
    real_t least;
#endif

    scale = max_abs(H, n * n, 0);
    scale = max_abs(f, n, scale);
    scale = max_abs(A, m * n, scale);
    scale = max_abs(b, m, scale);
    start = scale > 1 ? MPC_SQRT(scale) : (real_t)0.5;
    if (warm < 1)
        for (i = 0; i < n; i++) x[i] = 0;
    for (k = 0; k < m; k++) {
        if (warm < 2) dual[k] = start;
        if (warm < 3) slack[k] = start;
        mu += dual[k] * slack[k];
    }
    mu /= (real_t)m;
    for (i = 0; i < n; i++) {
        real_t s = -f[i];
        for (j = 0; j < n; j++) s -= H[i * n + j] * x[j];
        r_dual[i] = s;
    }
    add_transposed(A, dual, -1, r_dual, n, m);
    for (k = 0; k < m; k++) {
        real_t s = b[k];
        for (j = 0; j < n; j++) s -= A[k * n + j] * x[j];
        r_primal[k] = s;
    }

    for (iter = 1; iter <= max_iter; iter++) {
        for (k = 0; k < m; k++) weight[k] = dual[k] / slack[k];
        form_matrix(H, A, weight, M, n, m);
        if (!cholesky(M, n)) {
            real_t largest = 0;
            if (++failures > MAX_CHOLESKY_FAILURES) {
                status = MPC_CHOLESKY_FAILURE;
                break;
            }
            /* A small shift of the diagonal gives a usable, slightly wrong direction */
            scaling -= STEP_PENALTY;
            form_matrix(H, A, weight, M, n, m);
            for (i = 0; i < n; i++)
                if (M[i * n + i] > largest) largest = M[i * n + i];
            for (i = 0; i < n; i++) M[i * n + i] += 100 * (real_t)n * MPC_EPS * largest;
            if (!cholesky(M, n)) {
                status = MPC_CHOLESKY_FAILURE;
                break;
            }
        }

        /* extra is the centring term of Wright, later the correction of Mehrotra */
        for (k = 0; k < m; k++) {
            extra[k] = predictor ? 0 : mu * sigma / dual[k];
            scaled[k] = weight[k] * (r_primal[k] - extra[k]);
        }
        memcpy(rhs, r_dual, (size_t)n * sizeof(real_t));
        add_transposed(A, scaled, 1, rhs, n, m);
        memcpy(d_x, rhs, (size_t)n * sizeof(real_t));
        cholesky_solve(M, d_x, n);
        for (k = 0; k < m; k++) {
            real_t s = 0;
            for (j = 0; j < n; j++) s += A[k * n + j] * d_x[j];
            d_dual[k] = weight[k] * s - scaled[k];
            d_slack[k] = -slack[k] + extra[k] - slack[k] / dual[k] * d_dual[k];
        }
        alpha = step_length(dual, d_dual, slack, d_slack, m);
        if (!(alpha >= MPC_EPS)) {
            status = MPC_NUMERICAL_ERROR;
            break;
        }

        if (predictor) {
            real_t mu_affine = 0;
            alpha *= scaling;
            for (k = 0; k < m; k++)
                mu_affine += (dual[k] + alpha * d_dual[k]) * (slack[k] + alpha * d_slack[k]);
            ratio = mu_affine / (real_t)m / mu;
            sigma = ratio * ratio * ratio;
            if (sigma > MAX_CENTERING) sigma = MAX_CENTERING;
            for (k = 0; k < m; k++)
                extra[k] = (sigma * mu - d_dual[k] * d_slack[k]) / slack[k];
            add_transposed(A, extra, -1, rhs, n, m);
            memcpy(d_x, rhs, (size_t)n * sizeof(real_t));
            cholesky_solve(M, d_x, n);
            for (k = 0; k < m; k++) {
                real_t s = 0;
                for (j = 0; j < n; j++) s += A[k * n + j] * d_x[j];
                d_dual[k] = weight[k] * s - scaled[k] + extra[k];
                d_slack[k] = r_primal[k] - s - slack[k];
            }
            alpha = step_length(dual, d_dual, slack, d_slack, m);
            if (!(alpha >= MPC_EPS)) {
                status = MPC_NUMERICAL_ERROR;
                break;
            }
        }

        alpha *= scaling;
        for (i = 0; i < n; i++) {
            x[i] += alpha * d_x[i];
            r_dual[i] *= 1 - alpha;
        }
        ratio = mu;
        mu = 0;
        violation2 = violation1;
        violation1 = violation;
        violation = 0;
        for (k = 0; k < m; k++) {
            real_t s = b[k];
            dual[k] += alpha * d_dual[k];
            slack[k] += alpha * d_slack[k];
#ifdef MPC_SINGLE
            /* If dual * slack falls far below the tolerance, the weight dual / slack hides
             * the small eigenvalues of H in M. The limit keeps the slack error small. */
            least = (real_t)0.003 * tol / dual[k];
            if (least > (real_t)0.05 * tol * scale) least = (real_t)0.05 * tol * scale;
            if (slack[k] < least) slack[k] = least;
#endif
            for (j = 0; j < n; j++) s -= A[k * n + j] * x[j];
            r_primal[k] = s;
            mu += dual[k] * slack[k];
            if (MPC_FABS(s - slack[k]) > violation) violation = MPC_FABS(s - slack[k]);
        }
#ifdef MPC_SINGLE
        /* The recursion above does not see the rounding errors of the direction */
        for (i = 0; i < n; i++) {
            real_t s = -f[i];
            for (j = 0; j < n; j++) s -= H[i * n + j] * x[j];
            r_dual[i] = s;
        }
        add_transposed(A, dual, -1, r_dual, n, m);
#endif
        dual_error = max_abs(r_dual, n, 0);
        phi2 = phi1;
        phi1 = phi;
        phi = ((dual_error > violation ? dual_error : violation) + mu) / scale;
        mu /= (real_t)m;
        if (mu != mu || phi != phi) {
            status = MPC_NUMERICAL_ERROR;
            break;
        }
        if (mu <= tol && phi <= tol) {
            status = MPC_SOLVED;
            break;
        }
        if (iter > first_check && violation / scale > tol / 10) {
            int stalled = MPC_FABS(violation - violation1) < limit * violation &&
                          MPC_FABS(violation1 - violation2) < limit * violation1;
            if (stalled || (predictor && phi > phi1 && phi1 > phi2)) {
                status = MPC_INFEASIBLE;
                break;
            }
        }
        if (!predictor) {
            ratio = mu / ratio;
            sigma = ratio * ratio * ratio;
            if (sigma > MAX_CENTERING) sigma = MAX_CENTERING;
        }
    }
    *n_iter = iter > max_iter ? max_iter : iter;
    return status;
}

int mpc_qp_mehrotra(int n, int m, const real_t *H, const real_t *f, const real_t *A,
                    const real_t *b, real_t *x, real_t *dual, real_t *slack,
                    real_t *work, int warm, real_t tol, int max_iter, int *n_iter)
{
    return interior_point(n, m, H, f, A, b, x, dual, slack, work, warm, tol, max_iter,
                          n_iter, 1);
}

int mpc_qp_wright(int n, int m, const real_t *H, const real_t *f, const real_t *A,
                  const real_t *b, real_t *x, real_t *dual, real_t *slack,
                  real_t *work, int warm, real_t tol, int max_iter, int *n_iter)
{
    return interior_point(n, m, H, f, A, b, x, dual, slack, work, warm, tol, max_iter,
                          n_iter, 0);
}
