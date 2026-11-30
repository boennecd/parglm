#include <Rcpp.h>
#include <cmath>

// Return NULL for inputs that need the full binomial AIC calculation.
// [[Rcpp::export]]
SEXP bernoulli_aic(const Rcpp::NumericVector &y,
                   const Rcpp::NumericVector &n,
                   const Rcpp::NumericVector &mu,
                   const Rcpp::NumericVector &weights) {
  const R_xlen_t size = y.size();
  if (n.size() != size || mu.size() != size || weights.size() != size)
    return R_NilValue;

  long double log_likelihood = 0.;
  for (R_xlen_t i = 0; i < size; ++i) {
    const double response = y[i], probability = mu[i];
    if (n[i] != 1. || weights[i] != 1. ||
        (response != 0. && response != 1.) ||
        !(probability >= 0. && probability <= 1.))
      return R_NilValue;

    log_likelihood += response == 0. ? std::log1p(-probability) :
                                       std::log(probability);
  }
  return Rcpp::wrap(-2. * static_cast<double>(log_likelihood));
}
