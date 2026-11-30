# Follow-up optimization tests

These runs used the augmented block QR implementation at `205f3ae`.
The timings use Linux, R 4.5.0, GCC 14.2.0 with `-O3`, and an AMD
EPYC 9V74 with a two-vCPU quota. BLAS used one thread except in the
thread comparison. The fits used two package workers unless specified.

## Size row blocks by working memory

The native profile of the million-row, 50-covariate `LINPACK` fit
attributed 91% of CPU samples to `DGEQRF` with reference BLAS and 85%
with OpenBLAS. Both used the unblocked `DGEQR2` path at this width.

The test used `8 * (p + 4)` scratch bytes per row, where `p` includes
the intercept. It capped the nominal row-block size at 4 MiB or
8 MiB per worker. The package rounds the requested size before use
and can append the final partial block, which increases the actual
scratch allocation.
The table shows median `parglm.fit()` time in seconds from three
interleaved repetitions of each size.

| Rows | Covariates | Reference BLAS default → 4 MiB → 8 MiB | OpenBLAS default → 4 MiB → 8 MiB |
|---:|---:|---:|---:|
| 10,000 | 50 | 0.035 | 0.018 |
| 100,000 | 5 | 0.034 | 0.029 |
| 100,000 | 50 | 0.390 → 0.327 → 0.365 | 0.194 → 0.120 → 0.149 |
| 1,000,000 | 20 | 0.999 → 0.787 → 0.798 | 0.693 → 0.396 → 0.429 |
| 1,000,000 | 50 | 3.712 → 2.998 → 3.232 | 2.711 → 1.089 → 1.099 |

Both caps selected the existing block size in the first two cases.
Fit summaries agreed within a relative tolerance of `1e-10`. Rank,
iteration count, and convergence matched. On this host, 4 MiB
per worker is a good starting point for a default policy. Test the
policy with the expected number of package workers and Apple Accelerate.

## Binomial AIC

The R binomial callback constructs temporary vectors for trial counts,
weight ratios, rounded counts, and log probabilities. A one-pass native
callback calculates the Bernoulli log likelihood directly. For grouped
or weighted observations and other general inputs, it calls R's
standard binomial callback.
The callback returns the likelihood contribution to AIC. The fit
adds the rank penalty.

The table shows medians for the million-row, 20-covariate vignette
workload with `FAST`, OpenBLAS, and 10,000-row blocks. The AIC-only run
used nine paired repetitions. Each whole-fit run used seven.

| Timed operation | Standard AIC | Standalone AIC |
|:---|---:|---:|
| AIC calculation | 0.061 s | 0.019 s |
| `parglm.fit()` | 0.312 s | 0.255 s |
| `parglm()` | 0.958 s | 0.548 s |

The isolated calculation saved 42 ms. The median of the paired
prepared-fit differences was 45 ms. These comparisons estimate the
direct gain. The formula fit also includes R model preparation and
allocation costs. Its times ranged from 0.751 to 1.038 s with the
standard callback and 0.445 to 0.730 s with the standalone callback.
Median garbage collection time during the formula fit was 285 ms
and 135 ms, respectively. The earlier 21% was inclusive elapsed time
in a formula profile.

A separate `Rprofmem()` run on one million simulated Bernoulli
observations recorded 92 MB of R allocations for the standard callback
and 62 kB for the standalone callback.

A trial that reused the deviance took 12 ms for this Bernoulli input.
The direct log likelihood uses `log1p(-mu)` for failures to preserve
accuracy near zero. The test compares probabilities at both endpoints,
grouped counts, zero weights, and fractional weights with R's callback.
The whole-fit comparisons include the AIC, coefficients, convergence,
iterations, rank, and sampled fitted values and working weights.

From the package root, run these scripts with `R_LIBS` set to the
library that contains the candidate build. Set the BLAS thread count
to one before starting R. The AIC script requires Rcpp and a working
C++ compiler for `Rcpp::sourceCpp()`.

```sh
Rscript --vanilla benchmark/optimization-options.R block
Rscript --vanilla benchmark/optimization-options.R start
Rscript --vanilla benchmark/aic.R
```

To use the standalone callback in an experiment, source the script
and assign the callback explicitly to a binomial family. Use the
family object as the `family` argument to `parglm()` or `parglm.fit()`.

```r
source(file = "benchmark/aic.R")
family <- stats::binomial()
family$aic <- binomial_aic
```

## Other options

The local prototypes below test specific changes and use the same
vignette inputs where applicable.

| Option | Finding |
|:---|:---|
| Do less work with blocks, sparsity, or a conditional solution | The row-block results above apply. The vignette uses dense matrices. A synthetic weighted Gaussian identity fit gave the same coefficients, AIC, deviance, weights, and fitted values after one weighted least-squares step. The median fell from 64 to 37 ms. The existing one-iteration limit also set `converged = FALSE`, so a direct solver would need its own convergence behavior. |
| Prepare and reuse state | C++ already borrows the design matrix and runs the full fit in one call. A prototype computed the logit mean and derivative from one exponential and cached the derivative in an 8 MB vector per million rows. OpenBLAS times moved from 0.366 to 0.349 s for the 20-covariate `FAST` fit and 1.063 to 1.060 s for the 50-covariate `LINPACK` fit. The timing ranges overlapped. An external pointer or a second layout would target repeated fits on the same matrix. |
| Use cheaper starts and share solver intermediates | Zero and intercept-only starts added an iteration. The OpenBLAS 100,000-row, 50-covariate fit went from 111 ms to 138–141 ms. The million-row, 20-covariate fit went from 408 ms to 460–464 ms. IRLS already forms its working response and weights together. An alternative gradient or Hessian would require a separate solver comparison. |
| Arrange data for the hot loop | The weighted matrix is contiguous by column. The loop copies and scales in one pass. Smaller row blocks improve the working set without a layout conversion. |
| Dispatch, batch, and vectorize | Method selection occurs outside row loops. GCC reported that the copy-and-scale loop vectorized. A local `ILAENV` override forced eight-column Householder panels on the 52-column system. With 10,000-row blocks, OpenBLAS time went from 1.024 to 0.742 s. Reference BLAS went from 3.031 to 3.152 s. |
| Reuse scratch storage | The package gives workers their own buffers and reuses them across IRLS iterations. The 4 MiB cap reduces the scratch allocation and working set together. |
| Move a measured R loop to C++ | The standalone AIC results above support one pass over the inputs and one native call. The package already uses a worker pool for fit blocks. |
| Use BLAS and LAPACK | The QR methods and `FAST` already use these libraries. With OpenBLAS and 10,000-row blocks, two package workers and one BLAS thread gave 1.031 s for the wide QR fit and 0.350 s for the `FAST` fit. One package worker and two BLAS threads gave 1.832 and 0.499 s. |
