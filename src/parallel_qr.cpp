#include "parallel_qr.h"
#include "LAPACK_wrappers.h"
#include <algorithm>
#include "constant.h"

namespace {
/* handles working memory */
static size_t wk_mem_per_thread  = 0L,
              current_wk_size    = 0L;
static std::unique_ptr<double[]> current_wk_mem =
  std::unique_ptr<double[]>();

double * get_working_memory(thread_pool const &pool){
  size_t const my_num = pool.get_id();
  return current_wk_mem.get() + my_num * wk_mem_per_thread;
}
} // namespace

void set_p_qr_working_memory(size_t const max_m, size_t const max_n,
                             size_t const n_threads){
  constexpr size_t const mult = cacheline_size() / sizeof(double),
                     min_size = 2L * mult;
  size_t m_dim = get_qr_mem_size(max_m, max_n);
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
}

qr_parallel::worker::worker
  (std::unique_ptr<qr_data_generator> generator,
   thread_pool &th_pool):
  my_generator(std::move(generator)), th_pool(th_pool) {}

qr_parallel::factored_chunk qr_parallel::worker::operator()(){
  arma::mat system = my_generator->get_chunk();
  const arma::uword n = system.n_rows, p = system.n_cols - 1L;
  arma::mat X(system.memptr(), n, p, false, true);
  arma::mat response(system.colptr(p), n, 1L, false, true);

  QR_base qr(X, get_working_memory(th_pool));
  qr.apply_qt(response);
  return {qr.R(), qr.pivot(), response.col(0).head(p)};
}

qr_parallel::qr_parallel(
  ptr_vec generators, thread_pool &pool):
  futures(), th_pool(pool)
  {
    while(!generators.empty()){
      submit(std::move(generators.back()));
      generators.pop_back();
    }
  }

void qr_parallel::submit(std::unique_ptr<qr_data_generator> generator){
  futures.push_back(th_pool.submit(worker(std::move(generator), th_pool)));
}

qr_parallel::get_stacks_res_obj qr_parallel::get_stacks_res(){
  get_stacks_res_obj out;

  arma::mat &R_stack = out.R_stack;
  arma::mat &F_stack = out.F_stack;
  arma::uword &p = out.p;
  p = 0L;
  arma::uword i = 0L;

  arma::uword const num_blocks = futures.size();
  bool is_first = true;
  for(auto &fut : futures){
    factored_chunk chunk = fut.get();
    if(is_first){
      p = chunk.R.n_rows;
      R_stack.set_size(p * num_blocks, p);
      F_stack.set_size(p * num_blocks, 1L);
      is_first = false;
    }
    for (arma::uword j = 0; j < p; ++j) {
      const arma::uword column = chunk.pivot[j];
      R_stack.submat(i * p, column, (i + 1L) * p - 1L, column) = chunk.R.col(j);
    }
    F_stack.rows(i * p, (i + 1L) * p - 1L) = chunk.F;

    ++i;
  }
  futures.clear();

  return out;
}

R_F qr_parallel::compute(){
  auto stacked = get_stacks_res();

  /* make new QR decomp and compute new F */
  QR_base qr(stacked.R_stack, current_wk_mem.get());
  qr.apply_qt(stacked.F_stack);
  arma::mat F = stacked.F_stack.rows(0, stacked.p - 1);

  return { qr.R(), qr.pivot(), std::move(F) };
}

qr_dqrls_res qr_parallel::compute_dqrls(const double tol){
  auto stacked = get_stacks_res();

  arma::vec y(stacked.F_stack.memptr(), stacked.F_stack.n_elem,
              false, true);
  auto o = dqrls_wrap(stacked.R_stack, y, tol);

  arma::uword di = std::min(o.qr.n_cols, o.qr.n_rows) - 1L;

  arma::mat R = o.qr.submat(0L, 0L, di, di);
  R = arma::trimatu(R);
  arma::uvec pivot(o.pivot.n_elem);
  for(arma::uword i = 0; i < o.pivot.n_elem; ++i)
    pivot[i] = o.pivot[i] - 1L;

  return { R_F { R, std::move(pivot), arma::mat() },
           o.coefficients, (arma::uword)o.rank };
}
