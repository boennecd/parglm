# Run from the package root.
# Rscript --vanilla benchmark/profile.R CASE THREADS METHOD formula|fit [RPROF]
# Supply RPROF to sample R. For native sampling, use a PARGLM_PROF build.

source(file = "benchmark/compare.R")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) %in% c(4L, 5L), args[[1L]] %in% names(x = vignette_sizes),
          args[[4L]] %in% c("formula", "fit"))
size <- vignette_sizes[[args[[1L]]]]
df <- vignette_data(n = size[["n"]], p = size[["p"]])
family <- binomial()
control <- parglm::parglm.control(
  nthreads = as.integer(x = args[[2L]]), method = args[[3L]]
)
run <- if (args[[4L]] == "fit") {
  x <- model.matrix(object = y ~ ., data = df)
  function() parglm::parglm.fit(x = x, y = df$y, family = family, control = control)
} else {
  function() parglm::parglm(formula = y ~ ., data = df, family = family, control = control)
}

if (length(x = args) == 5L) {
  invisible(run())
  Rprof(filename = args[[5L]], interval = 0.01)
  for (i in seq_len(length.out = 3L)) {
    invisible(run())
  }
  Rprof(filename = NULL)
  print(x = summaryRprof(filename = args[[5L]])$by.self)
} else {
  result <- run()
  print(x = c(deviance = result$deviance, iter = result$iter))
}
