test_that(desc = "block QR preserves rank and weighted fits", code = {
  set.seed(seed = 67304L)
  n <- 64L
  first <- seq_len(length.out = n) <= n / 2
  a <- rnorm(n = n) * first
  b <- rnorm(n = n) * !first
  y <- 1 + a - b + rnorm(n = n)
  weights <- rep(x = c(0, 1, 2, 3), length.out = n)
  offset <- rnorm(n = n) / 3
  designs <- list(
    locally_singular = cbind("(Intercept)" = 1, a = a, b = b),
    globally_singular = cbind("(Intercept)" = 1, a = a, b = b, duplicate = a),
    square = cbind("(Intercept)" = 1, a = a, b = b)[c(2L, 3L, 34L), ]
  )

  for (name in names(x = designs)) {
    x <- designs[[name]]
    rows <- if (name == "square") c(2L, 3L, 34L) else seq_len(length.out = n)
    reference <- glm.fit(
      x = x, y = y[rows], weights = weights[rows], offset = offset[rows]
    )
    for (method in c("LINPACK", "LAPACK")) {
      run <- function() parglm.fit(
        x = x, y = y[rows], weights = weights[rows], offset = offset[rows],
        control = parglm.control(
          method = method, block_size = 32L,
          nthreads = if (name == "square") 1L else 2L
        )
      )
      info <- paste(name, method)
      if (name == "globally_singular" && method == "LAPACK") {
        expect_warning(object = fit <- run(), regexp = "Non-full rank problem")
      } else {
        fit <- run()
      }
      expect_true(object = fit$converged, info = info)
      expect_equal(object = fit$rank, expected = reference$rank, info = info)
      expect_equal(object = fit$fitted.values, expected = reference$fitted.values,
                   tolerance = 1e-10, info = info)
      expect_equal(object = fit$deviance, expected = reference$deviance,
                   tolerance = 1e-10, info = info)

      weighted_x <- x[, fit$qr$pivot, drop = FALSE] * sqrt(x = fit$weights)
      expect_equal(object = unname(obj = crossprod(x = fit$R)),
                   expected = unname(obj = crossprod(x = weighted_x)),
                   tolerance = 1e-10, info = info)
      if (method == "LAPACK") {
        weighted_y <- (y[rows] - offset[rows]) * sqrt(x = fit$weights)
        expect_equal(object = unname(obj = crossprod(x = fit$R, y = fit$qr$F)),
                     expected = unname(obj = crossprod(x = weighted_x, y = weighted_y)),
                     tolerance = 1e-10, info = info)
      }
    }
  }
})
