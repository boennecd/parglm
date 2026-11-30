# Benchmark the block QR methods

The workload uses the five logistic regression examples in
`vignettes/parglm.Rmd.orig` with its random seed. It measures elapsed time
for `parglm()` and `parglm.fit()`. The `parglm.fit()` timing starts with a
precomputed design matrix. Each method and worker count gets a warm-up
fit before the timed fits.

## Compare two builds

Run these commands from the root of the candidate checkout. Use the same
R, C++ compiler, BLAS, and LAPACK for both builds. On Apple silicon, check
the active BLAS with `extSoftVersion()[["BLAS"]]` before you build.

```sh
root="$PWD"
scratch="$(mktemp -d)"
git worktree add --detach "$scratch/baseline" 6f09353d21219910f498317a88cedd18f14a5ee2
mkdir "$scratch/baseline-lib" "$scratch/candidate-lib"
printf 'CXXFLAGS += -O3 -Wall -pedantic\nCXX17FLAGS += -O3 -Wall -pedantic\n' > "$scratch/Makevars"
export R_MAKEVARS_USER="$scratch/Makevars"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1
R CMD INSTALL --preclean --library="$scratch/baseline-lib" "$scratch/baseline"
R CMD INSTALL --preclean --library="$scratch/candidate-lib" "$root"
R_LIBS="$scratch/baseline-lib" Rscript --vanilla benchmark/compare.R baseline 1,2 "$scratch/base.rds"
R_LIBS="$scratch/candidate-lib" Rscript --vanilla benchmark/compare.R candidate 1,2 "$scratch/candidate.rds"
Rscript --vanilla benchmark/compare-results.R "$scratch/base.rds" "$scratch/candidate.rds"
```

To repeat the comparison with four workers on an Apple M1, use `1,2,4` in
both benchmark commands. To run a shorter benchmark, add the number of
repetitions and the cases you want, for example `5 100k-50,1m-20`.
The output shows each median and its interquartile range. The RDS files
store every timing and the fit summaries. The comparison checks rank,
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
