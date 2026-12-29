/* Model predictive controller. Call mpc_init once, then mpc_step at each sample.
 *
 * All values are in plant units. The operating point is handled inside. */
#ifndef MPC_CONTROLLER_H
#define MPC_CONTROLLER_H

#include "mpc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int status;     /* 1 solved, 0 no constraint active, negative: see mpc_qp.h */
    int iterations; /* iterations of the quadratic programming solver */
} mpc_info_t;

void mpc_init(void);

/* y            measured outputs
 * setpoint     controlled outputs, or the whole horizon with MPC_LOOK_AHEAD
 * disturbance  measured disturbances, ignored if there are none
 * u            manipulated inputs to apply now (output) */
void mpc_step(const real_t *y, const real_t *setpoint, const real_t *disturbance,
              real_t *u, mpc_info_t *info);

/* Overwrite the predicted increments (states, then outputs) and the last input. Call it
 * between two steps, for example if the actuator did not carry out the last command.
 * A null pointer leaves that part unchanged. */
void mpc_set_memory(const real_t *increment, const real_t *u);

/* Predicted outputs at the next sample and the present state estimate */
void mpc_get_model_output(real_t *y);
void mpc_get_model_state(real_t *x);

#ifdef __cplusplus
}
#endif
#endif
