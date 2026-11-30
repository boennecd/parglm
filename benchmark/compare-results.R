# Rscript --vanilla benchmark/compare-results.R BASELINE.rds CANDIDATE.rds

args <- commandArgs(trailingOnly = TRUE)
if (length(x = args) != 2L) {
  stop("Supply the baseline and candidate RDS files.")
}
baseline <- readRDS(file = args[[1L]])
candidate <- readRDS(file = args[[2L]])
stopifnot(
  identical(x = baseline$threads, y = candidate$threads),
  identical(x = baseline$blas_threads, y = candidate$blas_threads),
  identical(x = baseline$session[c("BLAS", "LAPACK")],
            y = candidate$session[c("BLAS", "LAPACK")]),
  identical(x = names(x = baseline$cases), y = names(x = candidate$cases))
)

for (name in names(x = baseline$cases)) {
  before <- baseline$cases[[name]]
  after <- candidate$cases[[name]]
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
      "%-8s %-18s %7.3f s -> %7.3f s (%5.2fx)\n",
      name, key, baseline_seconds, candidate_seconds,
      baseline_seconds / candidate_seconds
    ))
  }
}
