/* Processor in the loop. The host sends one sample, the target answers with the input.
 *
 * Host to target: byte 'I' (initialise) or byte 'S' followed by y, setpoint and
 * disturbance. Target to host: byte 'R' after 'I', or u, status, iterations and the
 * execution time in microseconds after 'S'. Numbers are little endian, real_t or int32.
 *
 * Replace the three pil_ functions by the serial driver and a hardware timer of the
 * target. The versions below use the standard streams of a computer. */
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <time.h>

#include "mpc_controller.h"
#include "mpc_data.h"

static int pil_read(void *data, size_t size) { return fread(data, 1, size, stdin) == size; }
static void pil_write(const void *data, size_t size)
{
    fwrite(data, 1, size, stdout);
    fflush(stdout);
}
static uint32_t pil_microseconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint32_t)((uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u);
}

int main(void)
{
    char command;
    while (pil_read(&command, 1)) {
        if (command == 'I') {
            mpc_init();
            pil_write("R", 1);
        } else if (command == 'S') {
            real_t y[MPC_N_MEASURED], r[MPC_N_SETPOINT], u[MPC_N_MANIPULATED];
            real_t d[MPC_N_DISTURBANCES + 1] = {0};
            int32_t reply[3];
            mpc_info_t info;
            uint32_t start;
            if (!pil_read(y, sizeof(y)) || !pil_read(r, sizeof(r))) return 1;
            if (MPC_N_DISTURBANCES > 0 &&
                !pil_read(d, MPC_N_DISTURBANCES * sizeof(real_t)))
                return 1;
            start = pil_microseconds();
            mpc_step(y, r, d, u, &info);
            reply[2] = (int32_t)(pil_microseconds() - start);
            reply[0] = info.status;
            reply[1] = info.iterations;
            pil_write(u, sizeof(u));
            pil_write(reply, sizeof(reply));
        }
    }
    return 0;
}
