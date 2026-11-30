# From the package root, run Rscript --vanilla benchmark/optimization-options.R block
# Use start in place of block to compare logistic regression starting values.
source(file = "benchmark/compare.R")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) == 1L, args[[1L]] %in% c("block", "start"))
phase <- args[[1L]]
cases <- if (phase == "block") names(x = vignette_sizes) else c("100k-50", "1m-20")
for (name in cases) {
  size <- vignette_sizes[[name]]
  df <- vignette_data(n = size[["n"]], p = size[["p"]])
  x <- model.matrix(object = y ~ ., data = df)
  y <- as.numeric(x = df$y)
  p <- ncol(x = x)
  n <- nrow(x = x)
  fam <- binomial()
  ctl <- parglm::parglm.control(method = "LINPACK", nthreads = 2L)
  if (phase == "block") {
    default <- n %/% 2L
    bytes_per_row <- 8L * (p + 4L)
    blocks <- c(
      default = default,
      `4 MiB` = min(default, (4L * 1024L^2) %/% bytes_per_row),
      `8 MiB` = min(default, (8L * 1024L^2) %/% bytes_per_row)
    )
    names_unique <- names(x = blocks)[!duplicated(x = blocks)]
    ctrls <- lapply(X = blocks[names_unique], FUN = function(block) {
      parglm::parglm.control(method = "LINPACK", nthreads = 2L, block_size = block)
    })
    starts <- rep(x = list(NULL), times = length(x = ctrls))
  } else {
    starts <- list(default = NULL, zero = numeric(length = p),
                   intercept = c(qlogis(p = mean(x = y)), numeric(length = p - 1L)))
    ctrls <- setNames(object = rep(x = list(ctl), times = length(x = starts)),
                     nm = names(x = starts))
    ctrls <- lapply(X = ctrls, FUN = function(ctl) {
      ctl$block_size <- 10000L
      ctl
    })
  }
  run <- function(j) parglm::parglm.fit(
    x = x, y = y, family = fam, control = ctrls[[j]], start = starts[[j]]
  )
  ref <- run(j = 1L)
  cat("\n", phase, name, "default iter", ref$iter, "\n")
  if (phase == "block") print(x = blocks)
  for (j in seq_along(along.with = ctrls)) {
    fit <- run(j = j)
    stopifnot(fit$converged)
    if (phase == "block") {
      stopifnot(isTRUE(x = all.equal(target = fit_summary(fit = ref),
                                    current = fit_summary(fit = fit), tolerance = 1e-10)))
    }
    cat(names(x = ctrls)[[j]], "iter", fit$iter, "maximum coefficient delta",
        max(abs(x = fit$coefficients - ref$coefficients)), "weight delta",
        max(abs(x = fit$weights - ref$weights)), "\n")
  }
  times <- matrix(data = NA_real_, nrow = 3L, ncol = length(x = ctrls),
                  dimnames = list(NULL, names(x = ctrls)))
  for (i in seq_len(length.out = nrow(x = times))) {
    for (j in sample.int(n = length(x = ctrls))) {
      gc()
      times[i, j] <- system.time(expr = invisible(run(j = j)), gcFirst = FALSE)[["elapsed"]]
    }
  }
  print(x = times)
  print(x = apply(X = times, MARGIN = 2L, FUN = median))
  flush.console()
  rm(df, x, ref, fit, y)
  invisible(gc())
}
