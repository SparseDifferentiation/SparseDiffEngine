# CVXPY DNLP Differentiation Engine

This repository contains a **C implementation of the differentiation engine used by CVXPY** for its extension to **Disciplined Nonlinear Programming** [(DNLP)](https://github.com/cvxgrp/DNLP).

The library provides low-level routines for computing sparse Jacobians and Hessians required by nonlinear programming solvers. The library is intended as a **backend component** and is not meant to be used directly by end users.

## Binary-sum performance regression

The engine's binary-sum callers require the matching `sparsediff_linalg`
allocator API: `matrix *sum_matrices_alloc(A, B)`. Update the library submodule
and engine callers together. Four-way/n-way sums are unchanged.

Run the deterministic issue #47 workload independently of the other profiles:

```bash
cmake -S . -B build/profile -DCMAKE_BUILD_TYPE=Release -DPROFILE_ONLY=ON
cmake --build build/profile --target binary_sum_profile
VECLIB_MAXIMUM_THREADS=1 ./build/profile/binary_sum_profile > binary-sums.csv
```

On OpenBLAS, use `OPENBLAS_NUM_THREADS=1` instead. Keep the BLAS backend, thread
settings, compiler, host, and inputs identical for before/after comparisons.
The profile covers dense affine residuals, nonlinear compositions, a variable
intercept, two variable blocks, multinomial logit, and an incomplete sparse
control. Each case reports initialization separately, then the median/min/max
of 21 samples after five warmups. Gradient samples include root forward and
Jacobian evaluation; Hessian samples include those plus Hessian evaluation.
Legitimate affine caching remains enabled. No conversions, reference checks,
or printing are included in those evaluation timings.

For a baseline, build engine `1efa7c26` with library `a8ee39ff` in an isolated
checkout, copying only `tests/issue47_models.h`,
`tests/profiling/profile_binary_sums.c`, and the profiling CMake target into it.
Do not copy the allocator migration. Compare the output value, gradient/Hessian
sums and norms, and structural counts alongside timings. Kind codes are
0=sparse, 1=permuted-dense, 2=stacked; `focus_h_kind=-1` means that intermediate
Hessian was not allocated. The logit intermediate still has an n-way sparse
Hessian sum, even when its Jacobian and the final Hessian are dense.
Wall-clock results are diagnostic, not CI pass/fail thresholds.

