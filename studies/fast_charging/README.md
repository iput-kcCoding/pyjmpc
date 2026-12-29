# Fast charging study

Compares linear MPC, nonlinear MPC and CC-CV charging of one LG M50 cell from 10 % SOC.

```bash
export ACADOS_SOURCE_DIR=/path/to/acados
export LD_LIBRARY_PATH=$ACADOS_SOURCE_DIR/lib
export PYTHONPATH=$ACADOS_SOURCE_DIR/interfaces/acados_template
for part in closed_loops linear_check ipopt_check sensitivity embedded \
            timing_short timing_long; do python run_study.py $part; done
python run_dfn.py     # needs PyBaMM, may run in another environment
```

Versions used: acados `48e223e` (with BLASFEO `75078e2` and HPIPM `36cef13`), CasADi 3.8.2,
PyBaMM 26.12.1.0. The current limit of 1.5C is far above the 0.7C of the datasheet and only
serves to make all limits active. Do not charge a real cell this way.
