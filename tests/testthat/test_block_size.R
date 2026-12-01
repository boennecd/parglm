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

for (method in c("LINPACK", "LAPACK", "FAST")) {
  test_that(desc = paste(method, "uses the memory target and the row floor"), code = {
    set.seed(seed = 7354)
    n <- 4000L
    family <- gaussian()
    control <- parglm.control(nthreads = 2L, method = method)
    expect_null(object = control$block_size)

    for (p in c(100L, 150L)) {
      x <- matrix(data = rnorm(n = n * p), nrow = n, ncol = p)
      y <- x[, 1L] + rnorm(n = n)
      # At 100 columns the memory target is larger. At 150 the 8 * p floor is larger.
      explicit_control <- control
      explicit_control$block_size <- if (p == 100L) 1260L else 1200L
      automatic <- parglm.fit(x = x, y = y, family = family, control = control)
      explicit <- parglm.fit(x = x, y = y, family = family, control = explicit_control)
      expect_identical(object = automatic, expected = explicit,
                       info = paste(p, "design columns"))
    }
  })
}

test_that(desc = "the automatic size follows the row cap at high worker counts", code = {
  requested_rows <- NULL
  local_mocked_bindings(
    parallelglm = function(..., block_size) {
      requested_rows <<- block_size
      stop("skip native fit", call. = FALSE)
    },
    .package = "parglm"
  )
  expect_error(object = parglm.fit(
    x = matrix(data = 1, nrow = 512L, ncol = 1L), y = seq_len(length.out = 512L),
    control = list(nthreads = 32L)
  ), regexp = "skip native fit")
  expect_equal(object = requested_rows, expected = 16)
})
