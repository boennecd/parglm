# Choose a block size for pivoted QR

The earlier speed experiment used unpivoted QR for each block. This
comparison uses `DGEQP3` for the block factorization and applies the
reflectors to the response in place. The final QR solver is selected
by the `method` argument.

## Choose a default

`block_size = NULL` selects the block size automatically. The previous
rule used about one block per worker. The new rule also uses the number
of design columns.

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

The first follow-up sweep compared 0.5, 1, 2, and 4 MiB targets on the
EPYC. The 1 MiB target was within 11% of the fastest setting in that
sweep.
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

## Sensitivity across CPU types

The second sweep timed 51 `LINPACK` workloads on five CPU types. Each
workload uses the vignette's binomial fit, with 25, 50, or 100 design
columns. The benchmark uses one or two package workers and one BLAS
thread.

- The AMD EPYC 9V74 used reference BLAS and OpenBLAS with R 4.5.0.
  The sweep used five interleaved repetitions at 40,000 rows. It also
  tested 250,000 rows with OpenBLAS and two workers.
- The Intel Xeon 6975P-C and Arm Neoverse-N2 used OpenBLAS with R 4.5.0.
  Each runner used three interleaved repetitions at 40,000 rows, then
  tested 100,000 rows with two workers. [Xeon job][xeon-cpu-study],
  [Neoverse job][neoverse-cpu-study]
- The Apple M1 and Intel Core i7-8700B used Apple Accelerate BLAS and
  R's bundled LAPACK with R 4.6.2. Each runner used the same design as
  the Linux runners. [macOS jobs][macos-cpu-study]

For each workload, divide the median elapsed time at each target by
the fastest median on its grid. The grid includes the previous
block-size rule. The table shows targets present in all 51 workloads.
For the 12 macOS workloads with seven-repetition repeats, the table
uses the repeat timings.

| Target (MiB) | Median slowdown | Within 10% of fastest | Within 15% of fastest |
|---:|---:|---:|---:|
| 0.75 | 3.9% | 39/51 | 44/51 |
| 1.00 | 3.8% | 43/51 | 48/51 |
| 1.25 | 4.1% | 42/51 | 46/51 |
| 1.50 | 4.0% | 40/51 | 46/51 |
| 2.00 | 9.0% | 39/51 | 47/51 |

From 0.75 to 1.5 MiB, the median slowdown changes by less than one
percentage point. Every target has workloads more than 15% slower
than their fastest setting. On the Xeon and Neoverse-N2, 1 MiB is
within 8% of the fastest setting in all 18 workloads. Across CPU
types, at 100 columns, 1.5 MiB is within about 11% of the fastest
setting in all 17 workloads. It is faster than 1 MiB in 13 of the
17 workloads at 100 columns and in 3 of the 17 at 25 columns.

The seven-repetition M1 sweep confirmed that the best target depends
on the workload. At 40,000 rows and 100 columns, 1 MiB took 0.284 s
and 1.5 MiB took 0.237 s. At 100,000 rows and 100 columns, the best
target shifted from 1.5 MiB in the first sweep to 1.25 MiB in the
repeat. In the repeat, 1 MiB took 0.592 s and 1.25 MiB took 0.554 s.
[M1 repeat][macos-arm-repeat]

The seven-repetition Intel Mac sweep put 1 MiB within 9% of the
fastest target in all six workloads. At 100,000 rows and 25 columns,
the 1 MiB target took 0.291 s in the first sweep, with an interquartile
range of 0.192 to 0.366 s. In the repeat, it was the fastest setting
at 0.084 s, with an interquartile range of 0.083 to 0.085 s.
[Intel Mac repeat][macos-intel-repeat]

On the EPYC, the 11-repetition repeat used reference BLAS, 40,000
rows, 25 columns, and two workers. Pinning the job to CPU pairs with
shared and separate guest L2 cache IDs gave different timing curves.
The 0.375 to 0.625 MiB targets were within 7% of the fastest setting
on both CPU pairs. The 1 MiB target was 10% and 18% slower than the
fastest setting for the separate and shared cache pairs, respectively.

Targets of 0.75, 1, and 1.5 MiB at 25, 50, and 100 columns gave a
median slowdown of 2.6%. Both this rule and the 1 MiB default were
within 10% of the fastest setting in 43 of 51 workloads. These
timings support keeping 1 MiB as the general default and using
1.5 MiB as a starting point for tuning at 100 columns.

[xeon-cpu-study]: https://github.com/boennecd/parglm/actions/runs/46582236890/job/142419385065
[neoverse-cpu-study]: https://github.com/boennecd/parglm/actions/runs/46582236890/job/142419384760
[macos-cpu-study]: https://github.com/boennecd/parglm/actions/runs/46582543213
[macos-arm-repeat]: https://github.com/boennecd/parglm/actions/runs/46583062195
[macos-intel-repeat]: https://github.com/boennecd/parglm/actions/runs/46583408322

## Compare the builds on Apple Silicon

Run the following command from a clone of the performance branch. Use
an arm64 R installation with a working package compiler. The script
installs both source revisions in separate temporary libraries. It
uses the local R compiler configuration for both builds and sets the
BLAS thread limits to one.

```sh
bash benchmark/m1.sh > parglm-m1.Rout 2>&1
```

The baseline is upstream commit `6f09353`. The candidate is the
current Git commit. The benchmark uses 100,000 rows and 25, 50, or
100 design columns, including the intercept. It tests `LINPACK`,
`LAPACK`, and `FAST` with 1, 2, 4, and 8 package workers.

The report compares the two builds with their automatic block sizes
and verifies the fit results. It then tests the previous block-size
rule and five memory targets within the candidate build. This sweep
shows how block size affects each method with the same code. The
default is five timed repetitions per setting. Pass a number as the
first argument to change it. The second and third arguments can
select different Git revisions.

### Compare QR block-size rules

Run the focused sweep to build the candidate once and test
`LINPACK` and `LAPACK` on the same inputs as the M1 benchmark.

```sh
bash benchmark/m1.sh --qr-floor > parglm-m1-qr-floor.Rout 2>&1
```

The sweep compares the current default, the previous rule, and three
experimental rules. Each experimental rule uses the 1 MiB target and
a minimum of `multiplier * p * workers` rows per block. The multipliers
are 8, 16, and 32. The sweep caps the target at the rows per worker and
uses at least `p` rows per block, as the package does.

Each line gives the requested block size before native rounding, the
median and interquartile range, and the individual timings in seconds.
Rules that request the same size share one set of timings. The script
checks the fitted results and interleaves the distinct sizes within
each repetition. Pass a number after `--qr-floor` to set the number of
repetitions. The optional next argument selects the candidate revision.

### Compare balanced blocks

Run the following command on an eight-worker machine.

```sh
bash benchmark/m1.sh --qr-balance > parglm-m1-qr-balance.Rout 2>&1
```

The sweep compares the current default with one, two, and four blocks
per worker for `LINPACK` and `LAPACK`. It uses 4 and 8 workers and
crosses 40,003 and 160,003 rows with 25, 40, 50, 60, and 100 design
columns. The columns include the intercept. Every setting has five
interleaved repetitions by default. The script checks the fit results.

The report includes the block size after native rounding, the number
of tasks, and the number of rows in the last block. The benchmark
skips a layout if rounding changes its intended task count. Equivalent
layouts share timings. The package adds any remaining rows to the last
block. In the balanced layouts shown here it is at most 5.4% larger
than the other blocks.

For a different set of workers, run the underlying R script with the
candidate installed in `R_LIBS` and the BLAS thread count set to one.

```sh
Rscript --vanilla benchmark/block-size.R 40003,160003 5 4 qr-balance LINPACK 25,40,50,60,100
Rscript --vanilla benchmark/block-size.R 40003,160003 5 4 qr-balance LAPACK 25,40,50,60,100
```

#### Hosted four-worker results

Each hosted job timed 20 workloads with R 4.6.2, four package workers,
and one BLAS thread. The table shows the median change from the 1 MiB default
for the 12 workloads with at least 50 design columns on each runner.
Positive values indicate longer elapsed time.

| Runner | One block per worker | Two blocks per worker | Four blocks per worker |
|:---|---:|---:|---:|
| AMD EPYC 9V74, OpenBLAS | +33.6% | +7.8% | +0.4% |
| Arm Neoverse-N2, OpenBLAS | +6.9% | +4.3% | −5.3% |
| Intel Core i7-8700B, R's bundled BLAS | +35.7% | +27.1% | +20.3% |

The one-block rule was slower in 34 of the 36 wider workloads across
the three hosts. The largest slowdown was 88% for `LAPACK` on the
EPYC with 160,003 rows and 100 columns. These results support keeping
1 MiB as the general default. [Hosted workflow][qr-balance-workflow]

[qr-balance-workflow]: https://github.com/boennecd/parglm/actions/runs/46707141894

### Measure the final solve

Let `b` be the rows per block, `p` the design columns, and `t` the
number of workers. In a tall design, the block QRs use about
`O(n * p^2)` work. The (serial) final QR uses about
`O((n / b) * p^3)` work. With ideal worker scaling, their time ratio
is proportional to `p * t / b`. The experimental floor scales `b`
with `p * t` to limit this ratio. The minimum, upper cap, and block
rounding still apply. In `FAST`, the final Cholesky depends on `p`.
The number of blocks affects the cross-product sum.

A temporary profiling build timed the final QR after collecting the
worker results. It timed the Cholesky and triangular solves in the
same way for `FAST`. The table shows medians in milliseconds across
five interleaved fits of the 100,000-row, 100-column example. The EPYC
used two package workers and one reference BLAS thread. All block
sizes gave equivalent fits. The 6,400-row block also tests the larger
size suggested by `floor-8` for eight workers.

| Method | Overall at 1,260 rows | Overall at 6,400 rows | Final solve at 1,260 rows | Final solve at 6,400 rows |
|:---|---:|---:|---:|---:|
| `LINPACK` | 1,334 | 1,380 | 141 | 25 |
| `LAPACK` | 1,342 | 1,408 | 185 | 33 |
| `FAST` | 728 | 799 | 0.9 | 0.7 |

The larger block made the QR reduction faster and the block work
slower on this EPYC setup. With OpenBLAS 0.3.29, the same change cut
the final solve from 49 to 8 ms for `LINPACK` and from 48 to 7 ms for
`LAPACK`. Overall fit times increased on the EPYC with either BLAS.
At 25 columns, both final QR timings were below 1 ms at 1 MiB. The
environment denied access to hardware cache counters, so the block
timings include the combined effects of cache reuse, BLAS kernels,
and scheduling.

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

Run the denser EPYC sweep and the two hosted runner grids with these
commands. The hosted jobs record the CPU, R version, and BLAS library.

```sh
Rscript --vanilla benchmark/block-size.R 40000 5 1,2 0,.375,.5,.625,.75,.875,1,1.125,1.25,1.5,1.75,2,2.5,3,4 LINPACK
Rscript --vanilla benchmark/block-size.R 250000 5 2 0,.625,.75,.875,1,1.125,1.25,1.5,1.75,2 LINPACK
Rscript --vanilla benchmark/block-size.R 40000 3 1,2 0,.5,.75,1,1.25,1.5,2,3,4 LINPACK
Rscript --vanilla benchmark/block-size.R 100000 3 2 0,.75,1,1.25,1.5,2 LINPACK
```

Use the following command for the seven-repetition macOS grid.

```sh
Rscript --vanilla benchmark/block-size.R 40000,100000 7 2 0,.625,.75,.875,1,1.125,1.25,1.5,1.75,2 LINPACK
```
