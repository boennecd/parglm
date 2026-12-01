# From the package root, run with R_LIBS set to the build to benchmark.
# Rscript --vanilla benchmark/block-size.R ROWS REPS WORKERS [MIB|qr-floor|qr-balance] [METHOD] [COLS]
# Separate multiple counts with commas. A zero MiB target uses one block
# per worker before the package rounds block sizes.

source(file = "benchmark/compare.R")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) %in% 3:6)
counts <- function(text) as.integer(x = strsplit(x = text, split = ",", fixed = TRUE)[[1L]])
rows <- counts(text = args[[1L]])
reps <- as.integer(x = args[[2L]])
workers <- counts(text = args[[3L]])
mode <- if (length(x = args) >= 4L) args[[4L]] else ""
qr_floor <- mode == "qr-floor"
qr_balance <- mode == "qr-balance"
qr_rules <- qr_floor || qr_balance
mib <- if (qr_rules) {
  numeric()
} else if (length(x = args) >= 4L) {
  as.numeric(x = strsplit(x = args[[4L]], split = ",", fixed = TRUE)[[1L]])
} else {
  c(0, .5, 1, 2, 4, 8, 16)
}
method <- if (length(x = args) >= 5L) args[[5L]] else "LINPACK"
columns <- if (length(x = args) >= 6L) counts(text = args[[6L]]) else c(25L, 50L, 100L)
stopifnot(length(x = rows) > 0L, all(rows >= 100L),
          length(x = reps) == 1L, reps >= 3L,
          length(x = workers) > 0L, all(workers >= 1L),
          length(x = columns) > 0L, all(columns >= 2L), max(columns) <= min(rows),
          method %in% c("LINPACK", "LAPACK", "FAST"))
if (qr_rules) {
  stopifnot(method %in% c("LINPACK", "LAPACK"))
} else {
  stopifnot(length(x = mib) > 0L, all(is.finite(x = mib)), all(mib >= 0), mib[[1L]] == 0)
}

loadNamespace(package = "parglm")
print(x = sessionInfo()[c("R.version", "BLAS", "LAPACK")])
print(x = find.package(package = "parglm"))

for (n in rows) {
  effective_workers <- unique(x = pmin(workers, max(1L, n %/% 16L)))
  for (p in columns) {
    # The vignette generator takes a covariate count. Here p includes the intercept.
    data <- vignette_data(n = n, p = p - 1L)
    x <- model.matrix(object = y ~ ., data = data)
    y <- as.numeric(x = data$y)
    family <- binomial()
    for (threads in effective_workers) {
      rows_per_worker <- floor(x = n / threads)
      if (qr_balance) {
        # Native QR rounds down to a multiple of 16 rows, with at least p rows.
        # It folds the remainder into the last block.
        tasks_per_worker <- c(1L, 2L, 4L)
        desired_tasks <- tasks_per_worker * threads
        current <- min(rows_per_worker, parglm:::default_block_size(p = p))
        targets <- c("current", paste0("balanced-", tasks_per_worker))
        blocks <- c(current, floor(x = n / desired_tasks))
        effective <- 16 * pmax(ceiling(x = p / 16), floor(x = blocks / 16))
        task_counts <- pmax(1, n %/% effective)
        final_rows <- n - (task_counts - 1) * effective
        keep <- c(TRUE, task_counts[-1L] == desired_tasks)
        if (any(!keep)) {
          cat(sprintf("Skipped %s at %d rows, %d columns and %d workers\n",
                      paste(targets[!keep], collapse = ", "), n, p, threads))
        }
        targets <- targets[keep]
        blocks <- blocks[keep]
        effective <- effective[keep]
        task_counts <- task_counts[keep]
        final_rows <- final_rows[keep]
      } else if (qr_floor) {
        targets <- c("current", "previous", "floor-8", "floor-16", "floor-32")
        cache_rows <- floor(x = 1024^2 / (8 * (p + 4L)))
        floors <- c(8, 16, 32) * p * threads
        blocks <- pmax(p, c(
          min(rows_per_worker, parglm:::default_block_size(p = p)),
          max(rows_per_worker, threads),
          pmin(rows_per_worker, pmax(cache_rows, floors))
        ))
      } else {
        blocks <- pmax(p, pmin(rows_per_worker, floor(x = mib * 1024^2 / (8 * (p + 4L)))))
        blocks[mib == 0L] <- max(p, rows_per_worker, threads)
        targets <- mib[!duplicated(x = blocks)]
        blocks <- unique(x = blocks)
      }
      block_keys <- if (qr_balance) effective else blocks
      first <- which(x = !duplicated(x = block_keys))
      controls <- lapply(X = first, FUN = function(j) {
        block <- if (qr_rules && j == 1L) NULL else blocks[[j]]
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
      times <- matrix(data = NA_real_, nrow = reps, ncol = length(x = first))
      for (i in seq_len(length.out = reps)) {
        for (j in sample.int(n = length(x = first))) {
          gc()
          times[i, j] <- system.time(expr = invisible(run(j = j)), gcFirst = FALSE)[["elapsed"]]
        }
      }
      for (j in seq_along(along.with = blocks)) {
        elapsed <- times[, match(x = block_keys[[j]], table = block_keys[first])]
        spread <- quantile(x = elapsed, probs = c(.25, .5, .75), names = FALSE)
        if (qr_balance) {
          cat(sprintf(fmt = "%s %7d rows %3d cols %4d workers %-10s %7d block %4d tasks %7d last  %.3f [%.3f, %.3f]  reps %s\n",
                      method, n, p, threads, targets[[j]], effective[[j]], task_counts[[j]],
                      final_rows[[j]], spread[[2L]], spread[[1L]], spread[[3L]],
                      paste(sprintf(fmt = "%.3f", elapsed), collapse = ",")))
        } else if (qr_floor) {
          cat(sprintf(fmt = "%s %7d rows %3d cols %4d workers %-8s %7d block  %.3f [%.3f, %.3f]  reps %s\n",
                      method, n, p, threads, targets[[j]], blocks[[j]],
                      spread[[2L]], spread[[1L]], spread[[3L]],
                      paste(sprintf(fmt = "%.3f", elapsed), collapse = ",")))
        } else {
          cat(sprintf(fmt = "%s %7d rows %3d cols %4d workers %4g MiB %7d block  %.3f [%.3f, %.3f]\n",
                      method, n, p, threads, targets[[j]], blocks[[j]],
                      spread[[2L]], spread[[1L]], spread[[3L]]))
        }
      }
      flush.console()
    }
    rm(data, x, y)
    invisible(gc())
  }
}
