# From the package root, run Rscript --vanilla benchmark/aic.R with the
# parglm installation selected by R_LIBS. Source this file for the callback.
Rcpp::sourceCpp(file = "benchmark/binomial-aic.cpp")

binomial_aic <- local(expr = {
  calculate <- bernoulli_aic
  fallback <- stats::binomial()$aic
  function(y, n, mu, wt, dev) {
    if (is.vector(x = y, mode = "numeric") && is.vector(x = n, mode = "numeric") &&
        is.vector(x = mu, mode = "numeric") && is.vector(x = wt, mode = "numeric")) {
      value <- calculate(y = y, n = n, mu = mu, weights = wt)
      if (!is.null(value)) return(value)
    }
    fallback(y = y, n = n, mu = mu, wt = wt, dev = dev)
  }
})

aic_timings <- function(baseline, candidate, repetitions) {
  invisible(baseline())
  invisible(candidate())
  gc.time(on = TRUE)
  on.exit(expr = gc.time(on = FALSE), add = TRUE)
  timings <- matrix(
    data = NA_real_, nrow = repetitions, ncol = 4L,
    dimnames = list(NULL, c("baseline", "candidate", "baseline GC", "candidate GC"))
  )
  runs <- list(baseline, candidate)
  for (i in seq_len(length.out = repetitions)) {
    order <- if (i %% 2L == 1L) c(1L, 2L) else c(2L, 1L)
    for (j in order) {
      gc()
      gc_start <- gc.time()[[3L]]
      timings[i, j] <- system.time(expr = invisible(runs[[j]]()), gcFirst = FALSE)[["elapsed"]]
      timings[i, j + 2L] <- gc.time()[[3L]] - gc_start
    }
  }
  print(x = timings)
  print(x = apply(X = timings, MARGIN = 2L, FUN = median))
}

if (sys.nframe() == 0L) {
  source(file = "benchmark/compare.R")
  df <- vignette_data(n = 1000000L, p = 20L)
  x <- model.matrix(object = y ~ ., data = df)
  y <- as.numeric(x = df$y)
  reference <- binomial()
  candidate <- reference
  candidate$aic <- binomial_aic
  control <- parglm::parglm.control(method = "FAST", nthreads = 2L, block_size = 10000L)
  fit <- function(family) parglm::parglm.fit(x = x, y = y, family = family, control = control)
  formula_fit <- function(family) parglm::parglm(
    formula = y ~ ., data = df, family = family, control = control
  )
  base_fit <- fit(family = reference)
  for (run in list(fit, formula_fit)) {
    stopifnot(isTRUE(x = all.equal(
      target = fit_summary(fit = run(family = reference)),
      current = fit_summary(fit = run(family = candidate)), tolerance = 1e-10
    )))
  }
  mu <- base_fit$fitted.values
  n <- wt <- rep.int(x = 1, times = length(x = y))
  calculate <- function(aic) aic(y = y, n = n, mu = mu, wt = wt, dev = base_fit$deviance)

  # Check the direct calculation at the boundaries and the fallback cases.
  edge_cases <- list(
    list(y = c(0, 0, 1, 1), n = rep.int(x = 1, times = 4L),
         mu = c(0, 1e-15, 1 - 1e-15, 1), wt = rep.int(x = 1, times = 4L)),
    list(y = c(0, 1), n = c(1, 1), mu = c(1, 0), wt = c(1, 1)),
    list(y = c(0, 1, 0), n = c(1, 1, 1), mu = c(.2, .5, .8), wt = c(0, 2, .5)),
    list(y = c(.5, 1, 0), n = c(4, 3, 0), mu = c(.4, .5, .7), wt = c(4, 6, 0)),
    list(y = c(FALSE, TRUE), n = c(1L, 1L), mu = c(.3, .7), wt = c(1L, 1L))
  )
  for (case in edge_cases) {
    args <- c(case, list(dev = 0))
    stopifnot(isTRUE(x = all.equal(
      target = do.call(what = reference$aic, args = args),
      current = do.call(what = candidate$aic, args = args), tolerance = 1e-13
    )))
  }
  for (p in c(1e-17, 1e-15, 1e-12)) {
    expected <- reference$aic(y = 0, n = 1, mu = p, wt = 1, dev = 0)
    actual <- candidate$aic(y = 0, n = 1, mu = p, wt = 1, dev = 0)
    stopifnot(expected > 0, abs(x = actual / expected - 1) < 1e-12)
  }

  cat("AIC only\n")
  aic_timings(baseline = function() calculate(aic = reference$aic),
              candidate = function() calculate(aic = candidate$aic), repetitions = 9L)
  cat("Prepared fit\n")
  aic_timings(baseline = function() fit(family = reference),
              candidate = function() fit(family = candidate), repetitions = 7L)
  rm(x, y, base_fit, mu, n, wt, fit, calculate)
  invisible(gc())
  cat("Formula fit\n")
  aic_timings(baseline = function() formula_fit(family = reference),
              candidate = function() formula_fit(family = candidate), repetitions = 7L)
}
