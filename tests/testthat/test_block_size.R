test_that(desc = "a block-size function receives the design column count", code = {
  x <- model.matrix(object = ~ wt + hp, data = mtcars)
  y <- mtcars$mpg
  family <- gaussian()
  calls <- integer(length = 0L)
  choose_block <- function(columns) {
    calls <<- c(calls, columns)
    16L
  }

  for (method in c("LINPACK", "LAPACK", "FAST")) {
    fit <- parglm.fit(
      x = x, y = y, family = family, control = list(method = method, nthreads = 2L,
                                   block_size = choose_block)
    )
    reference <- parglm.fit(
      x = x, y = y, family = family,
      control = list(method = method, nthreads = 2L, block_size = 16L)
    )
    expect_identical(object = fit, expected = reference)
  }
  expect_identical(object = calls, expected = rep.int(x = ncol(x = x), times = 3L))
})

test_that(desc = "block sizes require a finite scalar of at least one", code = {
  x <- matrix(data = 1, nrow = 4L, ncol = 1L)
  y <- 1:4
  invalid <- list(NULL, NA_real_, Inf, 0, .5, c(8L, 16L), "16", 1 + 1i)
  for (value in invalid) {
    expect_error(
      object = parglm.fit(x = x, y = y, control = list(block_size = function(p) value)),
      regexp = "block_size function must return a finite number of at least one"
    )
  }
  for (value in invalid[-1L]) {
    expect_error(object = parglm.control(block_size = value),
                 regexp = "block_size must be NULL")
  }
})

test_that(desc = "the automatic block size follows the column-width rule", code = {
  set.seed(seed = 7354)
  n <- 4000L
  p <- 100L
  x <- matrix(data = rnorm(n = n * p), nrow = n, ncol = p)
  y <- x[, 1L] + rnorm(n = n)
  family <- gaussian()
  automatic <- parglm.fit(
    x = x, y = y, family = family, control = list(nthreads = 2L)
  )
  explicit <- parglm.fit(
    x = x, y = y, family = family,
    control = list(nthreads = 2L, block_size = 1260L)
  )
  expect_identical(object = automatic, expected = explicit)
})
