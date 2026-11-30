#include "arma_n_rcpp.h"
#include "thread_pool.h"
#include "parallel_qr.h"
#include "family.h"
#include "R_BLAS_LAPACK.h"
#include <memory>
#include "constant.h"

#ifdef PARGLM_PROF
#include <gperftools/profiler.h>
#include <iostream>
#include <iomanip>
#include <ctime>
#include <sstream>
#endif

inline size_t floor_mult(size_t const num, size_t const denom){
  size_t const tmp = num / denom;
  return std::max(tmp, static_cast<size_t>(1L)) * denom;
}

/* the block size must be at least p so that each chunk has more rows than
 * columns; otherwise the R matrices from the chunk QRs have fewer rows than
 * columns and the stacking code writes out of bounds */
inline size_t get_block_size(size_t const b_size, size_t const p){
  size_t const mult = cacheline_size() / sizeof(double),
              floor = floor_mult(b_size, mult);
  if(floor >= p)
    return floor;
  return (p + mult - 1L) / mult * mult;
}

/* data holder class */
class data_holder_base {
public:
  arma::vec *beta;
  arma::vec beta_clean; /* NA-zeroed copy of beta; populated on the main
                         * thread before dispatching workers              */

  /* These are not const but should not be changed... */
  arma::mat &X;
  arma::vec &Ys;
  arma::vec &weights;
  arma::vec &offsets;
  arma::vec eta;
  arma::vec mu;

  const arma::uword max_threads, p, n;
  const glm_base &family;
  const arma::uword block_size;

  data_holder_base(
    arma::mat &X, arma::vec &Ys, arma::vec &weights, arma::vec &offsets,
    const arma::uword max_threads, const arma::uword p, const arma::uword n,
    const glm_base &family, arma::uword b_size = 10000):
    beta_clean(p),
    X(X), Ys(Ys), weights(weights), offsets(offsets), eta(Ys.n_elem),
    mu(Ys.n_elem),
    max_threads(max_threads), p(p), n(n), family(std::move(family)),
    block_size(get_block_size(b_size, p))
  { }
};

struct parallelglm_res {
  const arma::vec coefficients;
  const ::R_F R_F;
  const double dev;
  const arma::uword n_iter;
  const bool conv;
  const arma::uword rank;
  const arma::vec eta;
  const arma::vec mu;
  /* eta at the start of the final iteration, i.e., the eta that the working
   * weights used for R are computed from */
  const arma::vec eta_old;
};

const double double_one = 1., double_zero = 0.;
const int int_one = 1;
char char_N = 'N', char_U = 'U', char_T = 'T';


namespace {
constexpr size_t const max_wk_mem_keep = 10000000L / sizeof(double);

/* handles working memory */
static size_t wk_mem_per_thread  = 0L,
              current_wk_size    = max_wk_mem_keep;
static std::unique_ptr<double[]> current_wk_mem =
  std::unique_ptr<double[]>(new double[max_wk_mem_keep]);

double * get_working_memory(thread_pool const &pool){
  size_t const my_num = pool.get_id();
  return current_wk_mem.get() + my_num * wk_mem_per_thread;
}

void set_working_memory
  (size_t const max_n, size_t const max_p, size_t const n_threads){
  constexpr size_t const mult = cacheline_size() / sizeof(double),
                     min_size = 2L * mult;
  size_t m_dim = 4L * max_n + max_n * max_p;
  m_dim = std::max(m_dim, min_size);
  m_dim = (m_dim + mult - 1L) / mult;
  m_dim *= mult;
  wk_mem_per_thread = m_dim;

  size_t const n_t = std::max(n_threads, static_cast<size_t>(1L)) + 1L,
          new_size = n_t * m_dim;
  if(new_size > current_wk_size){
    current_wk_mem.reset(new double[new_size]);
    current_wk_size = new_size;

  }

  set_p_qr_working_memory(max_n, max_p, n_threads);
}

struct reset_working_memory {
  ~reset_working_memory() {
    if(current_wk_size > max_wk_mem_keep){
      current_wk_size = 0L;
      current_wk_mem.reset();
    }
  }
};

void set_working_memory(data_holder_base const &data){
  size_t const resid = data.n % data.block_size + 1L;
  set_working_memory(data.block_size + resid, data.p, data.max_threads);
}
} // namespace


/* Class to fit glm using QR updated in chunks */
class parallelglm_class_QR {
  using uword = arma::uword;

  class glm_qr_data_generator final : public qr_data_generator {
    const uword i_start, i_end;
    data_holder_base &data;
    thread_pool const & pool;

  public:
    glm_qr_data_generator
    (uword i_start, uword i_end, data_holder_base &data,
     thread_pool const &pool):
    i_start(i_start), i_end(i_end), data(data), pool(pool) {}

    arma::mat get_chunk() const override {
      /* assign objects for later use */
      arma::uword const n = i_end - i_start + 1;

      double * const wk_mem = get_working_memory(pool);
      size_t wk_cur = 0L;
      auto get_wk_mem = [&](size_t const siz){
        double * out = wk_mem + wk_cur;
        wk_cur += siz;
        return out;
      };

      arma::vec y(data.Ys.begin()      + i_start, n, false, true),
           weight(data.weights.begin() + i_start, n, false, true),
           offset(data.offsets.begin() + i_start, n, false, true),
              eta(data.eta.begin()     + i_start, n, false, true),
               mu(data.mu.begin()      + i_start, n, false, true),
                w(get_wk_mem(n)                 , n, false, true),
              var(get_wk_mem(n)                 , n, false, true),
       mu_eta_val(get_wk_mem(n)                 , n, false, true);

      const arma::uword p = data.X.n_cols;
      arma::mat system(get_wk_mem(n * (p + 1L)), n, p + 1L, false, true);
      arma::vec z(system.colptr(p), n, false, true);

      /* compute values for QR computation */
      data.family.variance(var, mu);
      data.family.mu_eta  (mu_eta_val, eta);

      for(size_t i = 0; i < n; ++i){
        z[i] = (eta[i] - offset[i]) + (y[i] - mu[i]) / mu_eta_val[i];
        w[i] = std::sqrt(weight[i] * mu_eta_val[i] * mu_eta_val[i] / var[i]);

        bool is_good = w[i] > 0 and mu_eta_val[i] != 0.;
        if(is_good)
          continue;

        /* also zero the working response; it may be non-finite (e.g. from a
         * zero mu_eta_val) and 0 * inf = nan would poison the QR */
        w[i] = 0.;
        z[i] = 0.;
      }

      /* Fused copy-and-scale: one memory pass instead of memcpy + DSCAL. */
      for(arma::uword j = 0; j < p; ++j){
        const double *src = data.X.colptr(j) + i_start;
        double       *dst = system.colptr(j);
        for(arma::uword i = 0; i < n; ++i)
          dst[i] = src[i] * w[i];
      }
      z %= w;

      return system;
    }
  };

  struct inner_output {
    arma::mat C;
    arma::vec c;
  };

  class get_inner_worker {
    const uword i_start, i_end;
    data_holder_base &data;
    thread_pool const &pool;

  public:
    get_inner_worker
    (uword i_start, uword i_end, data_holder_base &data,
     thread_pool const &pool):
    i_start(i_start), i_end(i_end), data(data), pool(pool) {}

    inner_output operator()() const {
      arma::mat system =
        glm_qr_data_generator(i_start, i_end, data, pool).get_chunk();
      const int n = system.n_rows, p = system.n_cols - 1L;
      arma::mat X(system.memptr(), n, p, false, true);
      arma::vec z(system.colptr(p), n, false, true);

      // get_inner reads and sums only the upper triangle.
      arma::mat C(p, p, arma::fill::none);
      R_BLAS_LAPACK::dsyrk(&char_U, &char_T, &p, &n, &double_one,
                          X.memptr(), &n, &double_zero, C.memptr(), &p);
      return {std::move(C), X.t() * z};
    }
  };

  class worker {
    const bool first_it;
    data_holder_base &data;
    const arma::uword i_start, i_end;

  public:
    worker(const bool first_it, data_holder_base &data,
           const arma::uword i_start, const arma::uword i_end):
    first_it(first_it), data(data), i_start(i_start), i_end(i_end) { }

    double operator()(){
      uword const n = i_end - i_start + 1;

      arma::vec eta(data.eta.begin() + i_start       , n, false, true);
      arma::vec mu (data.mu.begin()  + i_start       , n, false, true);
      arma::vec y     (data.Ys.begin()      + i_start, n, false, true);
      arma::vec weight(data.weights.begin() + i_start, n, false, true);
      arma::vec offset(data.offsets.begin() + i_start, n, false, true);

      if(first_it)
        data.family.initialize(eta, y, weight);
      else {
        std::memcpy(eta.begin(), offset.begin(), sizeof(double) * n);

        int n_i = n, p = data.beta_clean.n_elem, N = data.X.n_rows;
        R_BLAS_LAPACK::dgemv(
          &char_N, &n_i /*m*/, &p /*n*/, &double_one /*alpha*/,
          data.X.memptr() + i_start /*A*/, &N /*LDA*/,
          data.beta_clean.memptr() /*X*/, &int_one /*incx*/,
          &double_one /*beta*/, eta.memptr() /*Y*/, &int_one /*incy*/);
      }

      data.family.linkinv(mu, eta);

      return data.family.dev_resids(y, mu, weight);
    }
  };

  static double set_eta_n_mu(data_holder_base &data, bool first_it,
                             qr_parallel &pool, const bool use_start){
    /* Workers take the dgemv branch unless first_it && !use_start; populate
     * the NA-zeroed beta once here so each chunk does not have to. */
    bool const workers_use_beta = !first_it or use_start;
    if(workers_use_beta){
      data.beta_clean = *data.beta;
      for(auto c = data.beta_clean.begin(); c != data.beta_clean.end(); ++c)
        if(ISNA(*c))
          *c = 0.;
    }

    std::vector<std::future<double> > futures;
    uword n = data.X.n_rows, i_start = 0, i_end = 0.;

    for(; i_start < n; i_start = i_end + 1L){
      i_end = std::min(n - 1, i_start + data.block_size - 1);
      bool const is_end = i_end + data.block_size > n - 1;
      if(is_end and i_end < n - 1L)
        /* add extra from the residual chunk */
        i_end += n % data.block_size;
      futures.push_back(
        pool.th_pool.submit(worker(
          first_it and !use_start, data, i_start, i_end)));
    }

    double dev = 0;
    for(auto &f : futures)
      dev += f.get();

    return dev;
  }

  static void submit_tasks(data_holder_base &data, qr_parallel &pool){
    // setup generators
    uword n = data.X.n_rows, i_start = 0, i_end = 0.;

    for(; i_start < n; i_start = i_end + 1L){
      i_end = std::min(n - 1, i_start + data.block_size - 1);
      bool const is_end = i_end + data.block_size > n - 1;
      if(is_end and i_end < n - 1L)
        /* add extra from the residual chunk */
        i_end += n % data.block_size;
      pool.submit(
        std::unique_ptr<qr_data_generator>(
          new glm_qr_data_generator(i_start, i_end, data, pool.th_pool)));
    }
  }

  static R_F get_R_f(data_holder_base &data, qr_parallel &pool)
    {
      submit_tasks(data, pool);

      return pool.compute();
    }

  static qr_dqrls_res get_dqrls_res(data_holder_base &data, qr_parallel &pool,
                                 const double tol)
    {
      submit_tasks(data, pool);

      return pool.compute_dqrls(tol);
    }

  static inner_output get_inner(data_holder_base &data, qr_parallel &pool)
  {
    std::vector<std::future<inner_output> > futures;
    uword n = data.X.n_rows, i_start = 0, i_end = 0.;

    for(; i_start < n; i_start = i_end + 1L){
      i_end = std::min(n - 1, i_start + data.block_size - 1);
      bool const is_end = i_end + data.block_size > n - 1;
      if(is_end and i_end < n - 1L)
        /* add extra from the residual chunk */
        i_end += n % data.block_size;
      futures.push_back(
        pool.th_pool.submit(get_inner_worker(
            i_start, i_end, data, pool.th_pool)));
    }

    inner_output out;
    bool is_first = true;
    for(auto &f : futures){
      auto o = f.get();

      if(is_first){
        out.C.zeros(o.C.n_rows, o.C.n_cols);
        out.c.zeros(o.c.n_elem);
        is_first = false;
      }

      /* o.C has only its upper triangle populated by dsyrk; sum upper-only
       * here and symmetrise once at the end */
      arma::uword const p = o.C.n_cols;
      for(arma::uword j = 0; j < p; ++j){
        double const * src = o.C.colptr(j);
        double       * dst = out.C.colptr(j);
        for(arma::uword i = 0; i <= j; ++i)
          dst[i] += src[i];
      }
      out.c += o.c;
    }

    out.C = arma::symmatu(out.C);

    return out;
  }

public:
  static parallelglm_res compute(
      arma::mat &X, arma::vec &start, arma::vec &Ys,arma::vec &weights,
      arma::vec &offsets, const glm_base &family, double tol,
      int nthreads, arma::uword it_max, bool trace, std::string method,
      arma::uword block_size = 10000, const bool use_start = false){
    uword p = X.n_cols;
    uword n = X.n_rows;
    data_holder_base data(X, Ys, weights, offsets, nthreads, p, n, family,
                          block_size);

    set_working_memory(data);
    reset_working_memory do_reset;

    if(p != start.n_elem)
      Rcpp::stop("Invalid `start`");
    if(n != weights.n_elem)
      Rcpp::stop("Invalid `weights`");
    if(n != offsets.n_elem)
      Rcpp::stop("Invalid `offsets`");
    if(n != Ys.n_elem)
      Rcpp::stop("Invalid `Ys`");

    arma::vec beta = start;
    data.beta = &beta;
    arma::uword i, rank = 0L;
    double dev = 0.;
    std::unique_ptr<R_F> R_f_out;
    arma::vec eta_old;
    thread_pool th_pool(data.max_threads);
    qr_parallel pool(std::vector<std::unique_ptr<qr_data_generator>>(),
                     th_pool);
    for(i = 0; i < it_max; ++i){
      arma::vec beta_old = beta;

      if(i == 0)
        dev = set_eta_n_mu(data, true, pool, use_start);

      if(method == "LAPACK"){
        R_f_out.reset(new R_F(get_R_f(data, pool)));

        const arma::uword p = R_f_out->R.n_rows;
        const double rank_tol =
          std::min(1e-07, tol / 1000) * std::abs(R_f_out->R(0, 0));
        arma::uword p_rank = p;
        for(arma::uword j = 0; j < p; ++j){
          if(std::abs(R_f_out->R(j, j)) <= rank_tol){
            p_rank = j;
            break;
          }
        }
        rank = p_rank;

        beta.fill(NA_REAL);
        if(p_rank > 0){
          arma::mat R_sub = arma::trimatu(
            R_f_out->R.submat(0, 0, p_rank - 1, p_rank - 1));
          arma::vec gamma = R_f_out->F.col(0).head(p_rank);
          gamma = arma::solve(R_sub, gamma);
          for(arma::uword j = 0; j < p_rank; ++j)
            beta[R_f_out->pivot[j]] = gamma[j];
        }

      } else if(method == "LINPACK"){
        auto o = get_dqrls_res(data, pool, std::min(1e-07, tol / 1000));
        for(arma::uword i = 0; i < o.R_F.pivot.n_elem; ++i)
          beta[o.R_F.pivot[i]] = o.coefficients[i];
        rank = o.rank;
        R_f_out.reset(new R_F(std::move(o.R_F)));

      } else if(method == "FAST"){
        auto o = get_inner(data, pool);
        arma::uvec pivot(o.C.n_cols);
        for(arma::uword j = 0; j < o.C.n_cols; ++j)
          pivot[j] = j;
        R_f_out.reset(new R_F{
            arma::chol(o.C), std::move(pivot), std::move(o.c)});
        beta = arma::solve(R_f_out->R.t(), R_f_out->F.col(0),
                           arma::solve_opts::no_approx);
        beta = arma::solve(R_f_out->R    , beta,
                           arma::solve_opts::no_approx);
        rank = beta.n_elem;

      } else
        Rcpp::stop("method '" + method + "' not implemented");

      if(trace){
        Rcpp::Rcout << "it " << i << "\n"
                    << "beta_old:\t" << beta_old.t()
                    << "beta:    \t" << beta.t()
                    << "Delta norm is: "<< std::endl
                    << arma::norm(beta - beta_old, 2) << std::endl
                    << "deviance is " << dev << std::endl;
      }

      double devold = dev;
      eta_old = data.eta;
      data.beta = &beta;
      dev = set_eta_n_mu(data, false, pool, false);

      if(std::abs(dev - devold) / (.1 + std::abs(dev)) < tol)
        break;
    }

    return { beta, *R_f_out.get(), dev,
             std::min(static_cast<arma::uword>(i + 1L), it_max),
             i < it_max, rank, data.eta, data.mu, eta_old };
  }
};

// [[Rcpp::export]]
Rcpp::List parallelglm(
    arma::mat &X, arma::vec &Ys, std::string family, arma::vec start,
    arma::vec &weights, arma::vec &offsets, double tol,
    int nthreads, int it_max, bool trace, std::string method,
    arma::uword block_size, const bool use_start){
#ifdef PARGLM_PROF
  std::stringstream ss;
  auto t = std::time(nullptr);
  auto tm = *std::localtime(&t);
  ss << std::put_time(&tm, "profile-%d-%m-%Y-%H-%M-%S.log");
  Rcpp::Rcout << "Saving profile output to '" << ss.str() << "'" << std::endl;
  const std::string s = ss.str();
  ProfilerStart(s.c_str());
#endif

  std::unique_ptr<glm_base> fam = get_fam_obj(family);
  auto result = parallelglm_class_QR::compute(
    X, start, Ys, weights, offsets, *fam, tol, nthreads, it_max,
    trace, method, block_size, use_start);

#ifdef PARGLM_PROF
  ProfilerStop();
#endif

  return Rcpp::List::create(
    Rcpp::Named("coefficients") = Rcpp::wrap(result.coefficients),

    Rcpp::Named("R")      = Rcpp::wrap(result.R_F.R),
    Rcpp::Named("pivot")  = Rcpp::wrap(result.R_F.pivot + 1L),
    Rcpp::Named("F")      = Rcpp::wrap(result.R_F.F),
    Rcpp::Named("dev")    = result.dev,

    Rcpp::Named("n_iter") = result.n_iter,
    Rcpp::Named("conv")   = result.conv,
    Rcpp::Named("rank")   = result.rank,

    Rcpp::Named("eta")    = Rcpp::wrap(result.eta),
    Rcpp::Named("mu")     = Rcpp::wrap(result.mu),
    Rcpp::Named("eta_old") = Rcpp::wrap(result.eta_old));
}
