#ifndef QR_PARALLEL
#define QR_PARALLEL

#include "arma_n_rcpp.h"
#include "thread_pool.h"
#include <memory>
#include <list>

void set_p_qr_working_memory(size_t const max_m, size_t const max_n,
                             size_t const n_threads);

class qr_data_generator {
public:
  // The final column is the weighted response.
  virtual arma::mat get_chunk() const = 0;
  virtual ~qr_data_generator() = default;
};

/* Let x = QR. This holds the R matrix and f = Q^\top y. */
struct R_F {
  arma::mat R;
  arma::uvec pivot;
  arma::mat F;
};

struct qr_dqrls_res {
  ::R_F R_F;
  arma::vec coefficients;
  arma::uword rank;
};

class qr_parallel {
  using ptr_vec = std::vector<std::unique_ptr<qr_data_generator> >;

  struct factored_chunk {
    arma::mat R;
    arma::uvec pivot;
    arma::vec F;
  };

  class worker {
    std::unique_ptr<qr_data_generator> my_generator;
    thread_pool &th_pool;

  public:
    worker(std::unique_ptr<qr_data_generator>,
           thread_pool&);

    factored_chunk operator()();
  };

  std::list<std::future<factored_chunk> > futures;

  struct get_stacks_res_obj {
    arma::uword p;
    arma::mat R_stack;
    arma::mat F_stack;
  };

  get_stacks_res_obj get_stacks_res();

public:
  thread_pool &th_pool;

  qr_parallel(ptr_vec, thread_pool &);

  void submit(std::unique_ptr<qr_data_generator>);

  R_F compute();

  qr_dqrls_res compute_dqrls(const double);
};

#endif // QR_PARALLEL

