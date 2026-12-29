/* Number format of the controller. Define MPC_SINGLE for single precision. */
#ifndef MPC_TYPES_H
#define MPC_TYPES_H

#ifdef MPC_SINGLE
typedef float real_t;
#define MPC_EPS 1.1920929e-07F
#define MPC_SQRT sqrtf
#define MPC_FABS fabsf
#else
typedef double real_t;
#define MPC_EPS 2.220446049250313e-16
#define MPC_SQRT sqrt
#define MPC_FABS fabs
#endif

#endif
