/* Model predictive controller with static memory.
 *
 * Algorithm from the jMPC Toolbox, Copyright (C) 2009-2023 Jonathan Currie,
 * BSD 3-Clause License. The matrices that act on the state, the setpoint and the
 * disturbance are multiplied out by the code generator. */
#include "mpc_controller.h"

#include <math.h>
#include <string.h>

#include "mpc_data.h"
#include "mpc_qp.h"

static real_t dx[MPC_N_AUGMENTED];
static real_t dx_next[MPC_N_AUGMENTED];
static real_t x_sum[MPC_N_STATES];
static real_t u_dev[MPC_N_MANIPULATED];
static real_t f[MPC_N_VARIABLES];
static real_t z[MPC_N_VARIABLES];
#if MPC_N_DISTURBANCES > 0
static real_t d_old[MPC_N_DISTURBANCES];
static real_t dd[MPC_N_DISTURBANCES];
#endif
#if MPC_N_CONSTRAINTS > 0
static real_t b[MPC_N_CONSTRAINTS];
static real_t dual[MPC_N_CONSTRAINTS];
static real_t slack[MPC_N_CONSTRAINTS];
static real_t z_qp[MPC_N_VARIABLES];
static real_t work[MPC_QP_WORK(MPC_N_VARIABLES, MPC_N_CONSTRAINTS)];
static int warm;
#endif

/* r = r + sign * M v, with M stored by rows */
static void add_product(const real_t *M, const real_t *v, real_t sign, real_t *r, int rows,
                        int columns)
{
    int i, j;
    for (i = 0; i < rows; i++) {
        real_t s = 0;
        for (j = 0; j < columns; j++) s += M[i * columns + j] * v[j];
        r[i] += sign * s;
    }
}

void mpc_init(void)
{
    memcpy(dx, mpc_dx0, sizeof(dx));
    memcpy(x_sum, mpc_x0, sizeof(x_sum));
    memcpy(u_dev, mpc_u0, sizeof(u_dev));
#if MPC_N_DISTURBANCES > 0
    memcpy(d_old, mpc_d_op, sizeof(d_old));
#endif
#if MPC_N_CONSTRAINTS > 0
    warm = 0;
#endif
}

void mpc_step(const real_t *y, const real_t *setpoint, const real_t *disturbance,
              real_t *u, mpc_info_t *info)
{
    int i, j;
    real_t innovation[MPC_N_MEASURED], du[MPC_N_MANIPULATED];
    (void)disturbance;
    info->status = MPC_UNCONSTRAINED;
    info->iterations = 0;

    /* Estimator: correct the state increment, take over the measured outputs */
    for (i = 0; i < MPC_N_MEASURED; i++) {
        j = MPC_N_STATES + mpc_measured[i];
        innovation[i] = y[i] - mpc_y_op[i] - dx[j];
        dx[j] += innovation[i];
    }
    add_product(mpc_L, innovation, 1, dx, MPC_N_STATES, MPC_N_MEASURED);

    /* Gradient of the cost */
    for (i = 0; i < MPC_N_VARIABLES; i++) {
        real_t s = mpc_f0[i];
        for (j = 0; j < MPC_N_SETPOINT; j++) s -= mpc_Fr[i * MPC_N_SETPOINT + j] * setpoint[j];
        f[i] = s;
    }
    add_product(mpc_Fx, dx, 1, f, MPC_N_VARIABLES, MPC_N_AUGMENTED);
#if MPC_N_DISTURBANCES > 0
    for (i = 0; i < MPC_N_DISTURBANCES; i++) {
        dd[i] = disturbance[i] - d_old[i];
        d_old[i] = disturbance[i];
    }
    add_product(mpc_Fd, dd, 1, f, MPC_N_VARIABLES, MPC_N_DISTURBANCES);
#endif

    /* Unconstrained optimum, from the inverse of the scaled Hessian */
    for (i = 0; i < MPC_N_VARIABLES; i++) z[i] = 0;
    add_product(mpc_H_inv, f, -1, z, MPC_N_VARIABLES, MPC_N_VARIABLES);

#if MPC_N_CONSTRAINTS > 0
    memcpy(b, mpc_b0, sizeof(b));
    add_product(mpc_Bx, dx, 1, b, MPC_N_CONSTRAINTS, MPC_N_AUGMENTED);
    add_product(mpc_Bu, u_dev, 1, b, MPC_N_CONSTRAINTS, MPC_N_MANIPULATED);
#if MPC_N_DISTURBANCES > 0
    add_product(mpc_Bd, dd, 1, b, MPC_N_CONSTRAINTS, MPC_N_DISTURBANCES);
#endif
    for (i = 0; i < MPC_N_CONSTRAINTS && info->status == MPC_UNCONSTRAINED; i++) {
        real_t s = 0;
        for (j = 0; j < MPC_N_VARIABLES; j++) s += mpc_A[i * MPC_N_VARIABLES + j] * z[j];
        if (s > b[i]) info->status = MPC_SOLVED;
    }
    if (info->status == MPC_SOLVED) {
        info->status = MPC_QP_SOLVER(MPC_N_VARIABLES, MPC_N_CONSTRAINTS, mpc_H, f, mpc_A, b,
                                     z_qp, dual, slack, work, warm, MPC_TOLERANCE,
                                     MPC_ITERATION_LIMIT, &info->iterations);
        memcpy(z, z_qp, sizeof(z));
        /* Small values would hinder constraints from becoming active or inactive */
        for (i = 0; i < MPC_N_CONSTRAINTS; i++) {
            if (dual[i] < (real_t)0.1) dual[i] += (real_t)0.15;
            if (slack[i] < (real_t)0.1) slack[i] += (real_t)0.15;
        }
        /* Diverged multipliers would make the next problems fail as well */
        warm = MPC_WARM_START && info->status == MPC_SOLVED ? 3 : 0;
    } else {
        memcpy(z_qp, z, sizeof(z));
        warm = MPC_WARM_START ? 1 : 0;
    }
#endif

    /* First move, kept within the limits even if the solver stopped early */
    for (i = 0; i < MPC_N_MANIPULATED; i++) {
        real_t old = u_dev[i];
        du[i] = z[i] == z[i] ? z[i] : 0;
#if MPC_N_CONSTRAINTS > 0 && MPC_INPUT_LIMITS
        if (du[i] > mpc_du_max[i]) du[i] = mpc_du_max[i];
        if (du[i] < -mpc_du_max[i]) du[i] = -mpc_du_max[i];
        u_dev[i] = old + du[i];
        if (u_dev[i] < mpc_u_min[i]) u_dev[i] = mpc_u_min[i];
        if (u_dev[i] > mpc_u_max[i]) u_dev[i] = mpc_u_max[i];
        if (u_dev[i] != old + du[i]) du[i] = u_dev[i] - old;
#else
        u_dev[i] = old + du[i];
#endif
        u[i] = u_dev[i] + mpc_u_op[i];
    }

    /* Predict the next sample */
    memset(dx_next, 0, sizeof(dx_next));
    add_product(mpc_A_model, dx, 1, dx_next, MPC_N_AUGMENTED, MPC_N_AUGMENTED);
    add_product(mpc_Bu_model, du, 1, dx_next, MPC_N_AUGMENTED, MPC_N_MANIPULATED);
#if MPC_N_DISTURBANCES > 0
    add_product(mpc_Bd_model, dd, 1, dx_next, MPC_N_AUGMENTED, MPC_N_DISTURBANCES);
#endif
    memcpy(dx, dx_next, sizeof(dx));
    for (i = 0; i < MPC_N_STATES; i++) x_sum[i] += dx[i];
}

void mpc_set_memory(const real_t *increment, const real_t *u)
{
    int i;
    if (increment) memcpy(dx, increment, sizeof(dx));
    for (i = 0; u && i < MPC_N_MANIPULATED; i++) u_dev[i] = u[i] - mpc_u_op[i];
}

void mpc_get_model_output(real_t *y)
{
    int i;
    for (i = 0; i < MPC_N_OUTPUTS; i++) y[i] = dx[MPC_N_STATES + i] + mpc_y_op_full[i];
}

void mpc_get_model_state(real_t *x)
{
    int i;
    for (i = 0; i < MPC_N_STATES; i++) x[i] = x_sum[i] + mpc_x_op[i];
}
