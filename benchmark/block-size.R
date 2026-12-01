# From the package root, run with R_LIBS set to the build to benchmark.
# Rscript --vanilla benchmark/block-size.R ROWS REPS WORKERS [MIB] [METHOD]
# Separate multiple counts with commas. A zero MiB target uses one block
# per worker before the package rounds block sizes.

source(file = "benchmark/compare.R")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) %in% 3:5)
counts <- function(text) as.integer(x = strsplit(x = text, split = ",", fixed = TRUE)[[1L]])
rows <- counts(text = args[[1L]])
reps <- as.integer(x = args[[2L]])
workers <- counts(text = args[[3L]])
mib <- if (length(x = args) >= 4L) {
  as.numeric(x = strsplit(x = args[[4L]], split = ",", fixed = TRUE)[[1L]])
} else {
  c(0, .5, 1, 2, 4, 8, 16)
}
method <- if (length(x = args) >= 5L) args[[5L]] else "LINPACK"
stopifnot(length(x = rows) > 0L, all(rows >= 100L),
          length(x = reps) == 1L, reps >= 3L,
          length(x = workers) > 0L, all(workers >= 1L),
          length(x = mib) > 0L, all(is.finite(x = mib)), all(mib >= 0), mib[[1L]] == 0,
          method %in% c("LINPACK", "LAPACK", "FAST"))

loadNamespace(package = "parglm")
print(x = sessionInfo()[c("R.version", "BLAS", "LAPACK")])
print(x = find.package(package = "parglm"))

for (n in rows) {
  effective_workers <- unique(x = pmin(workers, max(1L, n %/% 16L)))
  for (p in c(25L, 50L, 100L)) {
    # The vignette generator takes a covariate count. Here p includes the intercept.
    data <- vignette_data(n = n, p = p - 1L)
    x <- model.matrix(object = y ~ ., data = data)
    y <- as.numeric(x = data$y)
    family <- binomial()
    for (threads in effective_workers) {
      rows_per_worker <- max(floor(x = n / threads), threads)
      blocks <- pmax(p, pmin(rows_per_worker, floor(x = mib * 1024^2 / (8 * (p + 4L)))))
      blocks[mib == 0L] <- max(p, rows_per_worker)
      targets <- mib[!duplicated(x = blocks)]
      blocks <- unique(x = blocks)
      controls <- lapply(X = blocks, FUN = function(block) {
        parglm::parglm.control(method = method, nthreads = threads, block_size = block)
      })
      run <- function(j) {
        parglm::parglm.fit(x = x, y = y, family = family, control = controls[[j]])
      }
      reference <- fit_summary(fit = run(j = 1L))
      stopifnot(reference$converged)
      for (j in seq_along(along.with = controls)[-1L]) {
        stopifnot(isTRUE(x = all.equal(target = reference,
                                      current = fit_summary(fit = run(j = j)),
                                      tolerance = 1e-10)))
      }
      times <- matrix(data = NA_real_, nrow = reps, ncol = length(x = blocks))
      for (i in seq_len(length.out = reps)) {
        for (j in sample.int(n = length(x = blocks))) {
          gc()
          times[i, j] <- system.time(expr = invisible(run(j = j)), gcFirst = FALSE)[["elapsed"]]
        }
      }
      for (j in seq_along(along.with = blocks)) {
        spread <- quantile(x = times[, j], probs = c(.25, .5, .75), names = FALSE)
        cat(sprintf(fmt = "%s %7d rows %3d cols %4d workers %4g MiB %7d block  %.3f [%.3f, %.3f]\n",
                    method, n, p, threads, targets[[j]], blocks[[j]],
                    spread[[2L]], spread[[1L]], spread[[3L]]))
      }
      flush.console()
    }
    rm(data, x, y)
    invisible(gc())
  }
}
