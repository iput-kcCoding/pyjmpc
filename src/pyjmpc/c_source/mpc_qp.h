/* Quadratic programming: min 1/2 x'Hx + f'x subject to Ax <= b.
 *
 * Derived from the solvers of the jMPC Toolbox,
 * Copyright (C) 2009-2023 Jonathan Currie, BSD 3-Clause License. */
#ifndef MPC_QP_H
#define MPC_QP_H

#include "mpc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Length of the work vector for n variables and m constraints */
#define MPC_QP_WORK(n, m) ((n) * (n) + 3 * (n) + 6 * (m))

#define MPC_SOLVED 1
#define MPC_UNCONSTRAINED 0
#define MPC_MAX_ITERATIONS (-1)
#define MPC_CHOLESKY_FAILURE (-2)
#define MPC_NUMERICAL_ERROR (-3)
#define MPC_INFEASIBLE (-4)

/* Matrices are stored by rows. x, dual and slack hold the warm start on entry, as far
 * as warm asks for it: 0 none, 1 x, 2 x and dual, 3 x, dual and slack. */
int mpc_qp_mehrotra(int n, int m, const real_t *H, const real_t *f, const real_t *A,
                    const real_t *b, real_t *x, real_t *dual, real_t *slack,
                    real_t *work, int warm, real_t tol, int max_iter, int *n_iter);
int mpc_qp_wright(int n, int m, const real_t *H, const real_t *f, const real_t *A,
                  const real_t *b, real_t *x, real_t *dual, real_t *slack,
                  real_t *work, int warm, real_t tol, int max_iter, int *n_iter);

#ifdef __cplusplus
}
#endif
#endif
