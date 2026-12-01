# Run with the package installed in the library selected by R_LIBS.
# Rscript --vanilla benchmark/compare.R LABEL THREADS OUTPUT [REPS] [CASES] [INTERFACE]
# THREADS and CASES accept comma-separated values. The default is the vignette cases.

vignette_sizes <- list(
  "10k-50" = c(n = 10000L, p = 50L),
  "100k-5" = c(n = 100000L, p = 5L),
  "100k-50" = c(n = 100000L, p = 50L),
  "1m-20" = c(n = 1000000L, p = 20L),
  "1m-50" = c(n = 1000000L, p = 50L)
)

column_sizes <- list(
  "100k-25cols" = c(n = 100000L, p = 24L),
  "100k-50cols" = c(n = 100000L, p = 49L),
  "100k-100cols" = c(n = 100000L, p = 99L)
)

vignette_data <- function(n, p) {
  set.seed(seed = 68024947)
  x <- matrix(
    data = rnorm(n = n * p, mean = 1 / p, sd = 1 / sqrt(p)),
    nrow = n, ncol = p
  )
  data.frame(y = 1 / (1 + exp(-(rowSums(x = x) - 1))) > runif(n = n), x)
}

fit_summary <- function(fit) {
  rows <- unique(x = round(x = seq.int(
    from = 1, to = length(x = fit$fitted.values), length.out = 1000L
  )))
  list(
    coefficients = fit$coefficients,
    fitted.values = fit$fitted.values[rows],
    working.weights = fit$weights[rows],
    deviance = fit$deviance,
    aic = fit$aic,
    rank = fit$rank,
    iter = fit$iter,
    converged = fit$converged
  )
}

benchmark_case <- function(size, threads, reps, interfaces = c("formula", "fit")) {
  df <- vignette_data(n = size[["n"]], p = size[["p"]])
  x <- model.matrix(object = y ~ ., data = df)
  family <- binomial()
  timings <- list()
  results <- list()

  for (nthreads in threads) {
    for (method in c("LINPACK", "LAPACK", "FAST")) {
      control <- parglm::parglm.control(nthreads = nthreads, method = method)
      runs <- list(
        formula = function() parglm::parglm(
          formula = y ~ ., data = df, family = family, control = control
        ),
        fit = function() parglm::parglm.fit(
          x = x, y = df$y, family = family, control = control
        )
      )
      for (interface in interfaces) {
        key <- paste(method, nthreads, interface, sep = "/")
        run <- runs[[interface]]
        result <- fit_summary(fit = run())
        stopifnot(result$converged)
        results[[key]] <- result
        elapsed <- numeric(length = reps)
        for (i in seq_len(length.out = reps)) {
          gc()
          elapsed[i] <- system.time(expr = invisible(run()), gcFirst = FALSE)[["elapsed"]]
        }
        timings[[key]] <- elapsed
        spread <- quantile(x = elapsed, probs = c(.25, .5, .75), names = FALSE)
        cat(sprintf(
          "%d rows, %d design columns  %-18s median %.3f s [%.3f, %.3f]\n",
          nrow(x = x), ncol(x = x), key, spread[2L], spread[1L], spread[3L]
        ))
        flush.console()
      }
    }
  }
  list(timings = timings, results = results)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(x = args) < 3L || length(x = args) > 6L) {
    stop("Usage: compare.R LABEL THREADS OUTPUT [REPS] [CASES] [INTERFACE]")
  }
  threads <- as.integer(x = strsplit(x = args[[2L]], split = ",", fixed = TRUE)[[1L]])
  reps <- if (length(x = args) >= 4L) as.integer(x = args[[4L]]) else 7L
  cases <- if (length(x = args) >= 5L) {
    strsplit(x = args[[5L]], split = ",", fixed = TRUE)[[1L]]
  } else {
    names(x = vignette_sizes)
  }
  interfaces <- if (length(x = args) == 6L) args[[6L]] else c("formula", "fit")
  sizes <- c(vignette_sizes, column_sizes)
  stopifnot(length(x = threads) > 0L, all(threads >= 1L), reps >= 3L,
            length(x = cases) > 0L, all(cases %in% names(x = sizes)),
            all(interfaces %in% c("formula", "fit")))
  loadNamespace(package = "parglm")
  report <- list(
    label = args[[1L]],
    package_path = normalizePath(path = find.package(package = "parglm")),
    threads = threads,
    blas_threads = Sys.getenv(x = c(
      "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
      "BLIS_NUM_THREADS", "OMP_NUM_THREADS"
    )),
    session = sessionInfo(),
    cases = lapply(X = sizes[cases], FUN = benchmark_case,
                   threads = threads, reps = reps, interfaces = interfaces)
  )
  saveRDS(object = report, file = args[[3L]])
}
