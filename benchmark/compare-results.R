# Rscript --vanilla benchmark/compare-results.R BASELINE.rds CANDIDATE.rds

args <- commandArgs(trailingOnly = TRUE)
if (length(x = args) != 2L) {
  stop("Supply the baseline and candidate RDS files.")
}
baseline <- readRDS(file = args[[1L]])
candidate <- readRDS(file = args[[2L]])
if (identical(x = baseline$package_path, y = candidate$package_path)) {
  stop("Install each build in a separate library before benchmarking.")
}
stopifnot(
  identical(x = baseline$threads, y = candidate$threads),
  identical(x = baseline$blas_threads, y = candidate$blas_threads),
  identical(x = baseline$session[c("R.version", "BLAS", "LAPACK")],
            y = candidate$session[c("R.version", "BLAS", "LAPACK")]),
  identical(x = names(x = baseline$cases), y = names(x = candidate$cases))
)

for (name in names(x = baseline$cases)) {
  before <- baseline$cases[[name]]
  after <- candidate$cases[[name]]
  stopifnot(identical(x = lengths(x = before$timings),
                      y = lengths(x = after$timings)))
  for (key in names(x = before$results)) {
    result <- all.equal(
      target = before$results[[key]], current = after$results[[key]], tolerance = 1e-10
    )
    if (!isTRUE(x = result)) {
      stop(paste(name, key, paste(result, collapse = "\n")))
    }

    baseline_seconds <- median(x = before$timings[[key]])
    candidate_seconds <- median(x = after$timings[[key]])
    cat(sprintf(
      "%-12s %-18s %7.3f s -> %7.3f s (%5.2fx)",
      name, key, baseline_seconds, candidate_seconds,
      baseline_seconds / candidate_seconds
    ))
    one_worker <- sub(pattern = "/[0-9]+/", replacement = "/1/", x = key)
    if (one_worker %in% names(x = before$timings)) {
      cat(sprintf(
        "  speedup vs one worker: %.2fx -> %.2fx",
        median(x = before$timings[[one_worker]]) / baseline_seconds,
        median(x = after$timings[[one_worker]]) / candidate_seconds
      ))
    }
    cat("\n")
  }
}
