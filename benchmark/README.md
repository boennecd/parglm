# Benchmark the block QR methods

This page records the experimental unpivoted block QR build at
`47fa87f`. The current branch uses `DGEQP3` for each block. See the
[block-size benchmark](block-size.md) for the column-width sweep and
the current default.

The workload uses the five logistic regression examples in
`vignettes/parglm.Rmd.orig` with its random seed. It measures elapsed time
for `parglm()` and `parglm.fit()`. The `parglm.fit()` timing starts with a
precomputed design matrix. Each method and worker count gets a warm-up
fit before the timed fits.

## Compare two builds

Run these commands from the checkout that contains the benchmark scripts. Use the same
R, C++ compiler, BLAS, and LAPACK for both builds. On Apple silicon, check
the active BLAS with `extSoftVersion()[["BLAS"]]` before you build.

```sh
scratch="$(mktemp -d)"
git worktree add --detach "$scratch/baseline" 6f09353d21219910f498317a88cedd18f14a5ee2
git worktree add --detach "$scratch/candidate" 47fa87f
mkdir "$scratch/baseline-lib" "$scratch/candidate-lib"
printf 'CXXFLAGS += -O3 -Wall -pedantic\nCXX17FLAGS += -O3 -Wall -pedantic\n' > "$scratch/Makevars"
export R_MAKEVARS_USER="$scratch/Makevars"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1
R CMD INSTALL --preclean --library="$scratch/baseline-lib" "$scratch/baseline"
R CMD INSTALL --preclean --library="$scratch/candidate-lib" "$scratch/candidate"
base_rev="$(git -C "$scratch/baseline" rev-parse HEAD)"
candidate_rev="$(git -C "$scratch/candidate" rev-parse HEAD)"
R_LIBS="$scratch/baseline-lib" Rscript --vanilla benchmark/compare.R "$base_rev" 1,2 "$scratch/base.rds"
R_LIBS="$scratch/candidate-lib" Rscript --vanilla benchmark/compare.R "$candidate_rev" 1,2 "$scratch/candidate.rds"
Rscript --vanilla benchmark/compare-results.R "$scratch/base.rds" "$scratch/candidate.rds"
```

To repeat the comparison with four workers on an Apple M1, use `1,2,4` in
both benchmark commands. To run a shorter benchmark, add the number of
repetitions and the cases you want, for example `5 100k-50,1m-20`.
The output shows each median and its interquartile range. The RDS files
store every timing, the fit summaries, and the loaded package path.
The comparison checks rank,
iterations, convergence, coefficients, sampled fitted values and working
weights, deviance, and AIC with a tolerance of `1e-10` for numerical values.

## Profile the baseline

Set `R_LIBS` to the baseline library to sample the formula and fit interfaces
with R's profiler.

```sh
R_LIBS="$scratch/baseline-lib" Rscript --vanilla benchmark/profile.R 1m-20 1 FAST formula "$scratch/formula.Rprof"
R_LIBS="$scratch/baseline-lib" Rscript --vanilla benchmark/profile.R 1m-20 1 FAST fit "$scratch/fit.Rprof"
```

On Linux with gperftools headers and libraries, append these flags to
`src/Makevars` in the scratch baseline checkout.

```make
PKG_CPPFLAGS += -DPARGLM_PROF
PKG_LIBS += -lprofiler
```

Install the profiling build into a separate library. Move the profile
output before you collect another profile.

```sh
mkdir "$scratch/profile-lib"
R CMD INSTALL --preclean --library="$scratch/profile-lib" "$scratch/baseline"
CPUPROFILE_FREQUENCY=500 R_LIBS="$scratch/profile-lib" Rscript --vanilla benchmark/profile.R 1m-50 1 LINPACK fit
google-pprof --text "$(R RHOME)/bin/exec/R" profile-*.log
```

## Bottlenecks

On Debian 13 with R 4.5.0, GCC 14.2.0, and the reference BLAS and LAPACK,
the native profile of the 1,000,000 by 50 `LINPACK` fit recorded 2,302
samples. The block QR factorization and response projection accounted
for about 71% and 23% of the samples. Both were hot at 100,000 by 50
with one and two package workers. For `FAST` at 1,000,000 by 20,
`dsyrk` accounted for about 60% of native samples at both worker counts.
R's profiler also showed that model frame and matrix construction
accounted for about 19% of sampled CPU time in the `FAST` formula fit.

The candidate appends the weighted response to each block of the
weighted design matrix. One Householder QR factorization transforms
the design matrix and response together. The final decomposition
pivots the stacked triangular factors and determines the rank using
the selected solver.

## Results

The reference BLAS runs used one BLAS thread on an AMD EPYC 9V74 with a
two-vCPU quota. Both builds used `-O3`. The baseline was `6f09353` and
the candidate implementation was `47fa87f`. Each entry shows the
median elapsed time in seconds, from baseline to candidate. There were
five timed repetitions per fit through 1,000,000 rows and 20 covariates
and three for the largest case.

The largest case at two workers uses the paired formula rerun with
the package checks idle. The two-worker prepared fits from the initial
run coincided with the package check.

| Rows | Covariates | Workers | Interface | LINPACK | LAPACK | FAST |
|---:|---:|---:|:---|---:|---:|---:|
| 10,000 | 50 | 1 | formula | 0.091 → 0.065 | 0.092 → 0.068 | 0.052 → 0.055 |
| 10,000 | 50 | 1 | fit | 0.083 → 0.056 | 0.076 → 0.063 | 0.042 → 0.044 |
| 10,000 | 50 | 2 | formula | 0.059 → 0.047 | 0.050 → 0.048 | 0.033 → 0.033 |
| 10,000 | 50 | 2 | fit | 0.049 → 0.037 | 0.043 → 0.037 | 0.027 → 0.025 |
| 100,000 | 5 | 1 | formula | 0.075 → 0.093 | 0.096 → 0.080 | 0.072 → 0.094 |
| 100,000 | 5 | 1 | fit | 0.040 → 0.048 | 0.044 → 0.049 | 0.036 → 0.042 |
| 100,000 | 5 | 2 | formula | 0.067 → 0.066 | 0.069 → 0.069 | 0.063 → 0.069 |
| 100,000 | 5 | 2 | fit | 0.039 → 0.038 | 0.039 → 0.035 | 0.035 → 0.029 |
| 100,000 | 50 | 1 | formula | 1.000 → 0.747 | 0.954 → 0.768 | 0.577 → 0.661 |
| 100,000 | 50 | 1 | fit | 0.897 → 0.783 | 0.859 → 0.667 | 0.460 → 0.467 |
| 100,000 | 50 | 2 | formula | 0.580 → 0.479 | 0.617 → 0.486 | 0.368 → 0.346 |
| 100,000 | 50 | 2 | fit | 0.474 → 0.421 | 0.502 → 0.386 | 0.256 → 0.260 |
| 1,000,000 | 20 | 1 | formula | 1.988 → 1.891 | 2.018 → 1.874 | 1.511 → 1.696 |
| 1,000,000 | 20 | 1 | fit | 1.731 → 1.533 | 1.616 → 1.662 | 1.123 → 1.147 |
| 1,000,000 | 20 | 2 | formula | 1.359 → 1.357 | 1.399 → 1.280 | 1.039 → 1.068 |
| 1,000,000 | 20 | 2 | fit | 0.980 → 0.883 | 0.954 → 0.961 | 0.656 → 0.666 |
| 1,000,000 | 50 | 1 | formula | 9.995 → 8.084 | 10.171 → 8.243 | 5.218 → 5.660 |
| 1,000,000 | 50 | 1 | fit | 9.523 → 7.274 | 9.579 → 7.712 | 4.645 → 4.939 |
| 1,000,000 | 50 | 2 | formula | 5.526 → 4.974 | 5.925 → 4.558 | 3.266 → 3.171 |

All 60 original fit comparisons passed. Rank, iteration count, and
convergence matched. The numerical fit summaries matched to a
relative tolerance of `1e-10`. The tolerance allows for roundoff from
the change in the order of the Householder transformations.

### Paired formula runs

For each build, start an R session with its own `R_LIBS`. Source
`benchmark/compare.R`. Generate `df` with `vignette_data()` using the
rows and covariates in the table. For each method, run the formula fit
once in each session as a warm-up. Then alternate the build order
in each pair of timed fits, starting with the candidate. Run `gc()`
before each timed fit.

```r
control <- parglm::parglm.control(nthreads = 2L, method = method)
system.time(
  expr = parglm::parglm(formula = y ~ ., data = df,
                        family = binomial(), control = control),
  gcFirst = FALSE
)[["elapsed"]]
```

A second paired run used OpenBLAS 0.3.29 with one BLAS thread and two
package workers. The 100,000-row, 50-covariate formula fit used five
timed repetitions per build. The medians in seconds were as follows.

- `LINPACK` 0.396 → 0.277 s
- `LAPACK` 0.339 → 0.276 s
- `FAST` 0.171 → 0.172 s

These measurements cover Linux. The commands above also run on Apple silicon.

See the [follow-up optimization tests](optimizations.md) for block-size
and starting-value comparisons and the standalone AIC callback.
