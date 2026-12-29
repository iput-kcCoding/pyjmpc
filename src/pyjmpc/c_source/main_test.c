/* Replays a recorded closed loop through the controller and reports the difference.
 * Each step starts from the recorded memory of the controller.
 * Exit code 0 means that the largest difference is below the threshold. */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <time.h>

#include "mpc_controller.h"
#include "mpc_data.h"
#include "mpc_test_data.h"

static double seconds(void)
{
#ifdef CLOCK_MONOTONIC
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(void)
{
    int k, i, total = 0, most = 0, failures = 0;
    double worst = 0, sum = 0, longest = 0;
    real_t u[MPC_N_MANIPULATED];
    mpc_info_t info;
    mpc_init();
    for (k = 0; k < TEST_SAMPLES; k++) {
        double t;
        /* Without this, rounding errors could grow: a controller may be unstable on its
         * own although the closed loop is stable. */
        mpc_set_memory(test_increment[k], test_u_old[k]);
        t = seconds();
        mpc_step(test_y[k], test_setpoint[k], test_disturbance[k], u, &info);
        t = seconds() - t;
        sum += t;
        if (t > longest) longest = t;
        total += info.iterations;
        if (info.iterations > most) most = info.iterations;
        if (info.status < 0) failures++;
        for (i = 0; i < MPC_N_MANIPULATED; i++) {
            double e = fabs((double)u[i] - (double)test_u[k][i]);
            if (e > worst) worst = e;
        }
    }
    printf("samples %d\n", TEST_SAMPLES);
    printf("largest input difference %.3e (threshold %.1e)\n", worst, TEST_THRESHOLD);
    printf("QP iterations %d, at most %d per sample, %d failures\n", total, most, failures);
    printf("time per sample: mean %.3f us, max %.3f us\n", 1e6 * sum / TEST_SAMPLES,
           1e6 * longest);
    printf("%s\n", worst < TEST_THRESHOLD ? "PASSED" : "FAILED");
    return worst < TEST_THRESHOLD ? 0 : 1;
}
