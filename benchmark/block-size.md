# Choose a block size for pivoted QR

The earlier speed experiment used unpivoted QR for each block. This
comparison uses `DGEQP3` for the block factorization and applies the
reflectors to the response in place. The final QR solver is selected
by the `method` argument.

## Choose a default

The default targets 1 MiB of working memory per block. A row uses
`8 * (p + 4)` bytes, where `p` is the number of design columns including
the intercept. The four extra entries hold the working response and
other values used to construct the weighted block.

The target is `max(8 * p, floor(1024^2 / (8 * (p + 4))))`. The
eight-rows-per-column floor keeps the stacked triangular factors small
for wide designs. The default then caps the target at approximately
the number of rows per worker. The package rounds block sizes and can
merge the final partial block, which increases the scratch needed for
that block.

| Design columns | Requested rows at the 1 MiB target |
|---:|---:|
| 25 | 4,519 |
| 50 | 2,427 |
| 100 | 1,260 |

To set the block size directly, supply a number. To calculate the
size from the number of columns, supply a function.

```r
parglm::parglm.control(block_size = 4096L)
parglm::parglm.control(block_size = function(p) max(1L, 100000L %/% p))
```

## Timings

The benchmark uses the vignette's simulated logistic regression with
exactly 25, 50, or 100 design columns. It times `parglm.fit()` with a
prepared design matrix. Linux runs used R 4.5.0, GCC 14.2.0 with `-O3`,
an AMD EPYC 9V74, and one BLAS thread. The two BLAS implementations
were the reference BLAS and OpenBLAS 0.3.29.

Each entry shows the median elapsed time in seconds from the previous
block-size rule to the 1 MiB target, with `DGEQP3` in both conditions.
The table reports two-worker `LINPACK` results over three timed fits
per condition.

| Rows | Columns | Reference BLAS | OpenBLAS |
|---:|---:|---:|---:|
| 100,000 | 25 | 0.121 → 0.102 | 0.060 → 0.053 |
| 100,000 | 50 | 0.449 → 0.381 | 0.190 → 0.113 |
| 100,000 | 100 | 1.658 → 1.309 | 0.759 → 0.348 |
| 250,000 | 25 | | 0.213 → 0.120 |
| 250,000 | 50 | | 0.623 → 0.282 |
| 250,000 | 100 | | 2.178 → 0.860 |

The follow-up sweep compared 0.5, 1, 2, and 4 MiB targets. The 1 MiB
target was within 11% of the fastest setting in every timed workload.
At 100,000 rows, one-worker `LINPACK` took 11–20% less time with
reference BLAS and 31–59% less with OpenBLAS. With two workers at the
same size, `FAST` took 12–15% less time with reference BLAS and 20–44%
less with OpenBLAS. `LAPACK` took 17–55% less time with OpenBLAS.

The pattern is consistent with better cache reuse. Block sizing also
changes load balance and scratch allocation. This sweep measures the
combined effect on fit time.

Each sweep checked coefficients, deviance, AIC, sampled fitted values
and working weights against the previous block-size rule. Rank,
iteration count, and convergence matched. With the block size held
fixed, the restored pivoted build matched upstream exactly in the
120 weighted Gaussian stress designs used to assess nearly dependent
columns.

Changing block boundaries can still change numerical rank near the
tolerance. In a separate synthetic `LINPACK` fit with 20,000 rows, 25
columns, and two workers, two columns differed by a component at the
relative tolerance of `1e-11`. The previous partition returned rank 24.
The new default returned rank 25, which matched the fit on an
orthogonal basis for the same design.

## Reproduce the sweep

Run from the package root with the selected build in `R_LIBS`. Control
the BLAS thread count outside R. The arguments give row counts,
repetitions, worker counts, memory targets in MiB, and the fit method.
Use `0` first to measure the previous block-size rule. The script reports
the median and interquartile range. The same commands can run with
Apple Accelerate for a machine-specific comparison.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1
Rscript --vanilla benchmark/block-size.R 100000 3 1,2 0,.5,1,2,4 LINPACK
Rscript --vanilla benchmark/block-size.R 250000 3 2 0,.5,1,2,4 LINPACK
Rscript --vanilla benchmark/block-size.R 100000 5 2 0,.5,1,2,4 FAST
Rscript --vanilla benchmark/block-size.R 100000 3 2 0,1,2,4 LAPACK
```
