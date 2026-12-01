#!/usr/bin/env bash
# Run from the performance branch with: bash benchmark/m1.sh > parglm-m1.Rout 2>&1
set -euo pipefail

if [ "$#" -gt 3 ]; then
  echo 'Usage: bash benchmark/m1.sh [REPS] [BASELINE_REV] [CANDIDATE_REV]' >&2
  exit 2
fi
reps=${1:-5}
if [[ ! "$reps" =~ ^[0-9]+$ ]] || [ "$reps" -lt 3 ]; then
  echo 'Supply at least three repetitions per setting.' >&2
  exit 2
fi

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
baseline=$(git rev-parse --verify "${2:-6f09353d21219910f498317a88cedd18f14a5ee2}^{commit}")
candidate=$(git rev-parse --verify "${3:-HEAD}^{commit}")
if [ "$baseline" = "$candidate" ]; then
  echo 'Supply different baseline and candidate revisions.' >&2
  exit 2
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/parglm-m1.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/deps"
export R_LIBS="$scratch/deps${R_LIBS:+:$R_LIBS}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1

printf 'Baseline:  %s\nCandidate: %s\nRepetitions per setting: %s\n' \
  "$baseline" "$candidate" "$reps"
if [ "$(uname -s)" = Darwin ]; then
  sysctl -n machdep.cpu.brand_string
fi
Rscript --vanilla -e 'print(sessionInfo()); print(La_library()); print(parallel::detectCores())'
Rscript --vanilla -e '
  packages <- c("Matrix", "parallelly", "Rcpp", "RcppArmadillo")
  missing <- packages[!vapply(X = packages, FUN = requireNamespace, FUN.VALUE = logical(1), quietly = TRUE)]
  if (length(x = missing)) {
    install.packages(pkgs = missing, lib = .libPaths()[[1L]], repos = "https://cloud.r-project.org")
    stopifnot(all(vapply(X = missing, FUN = requireNamespace, FUN.VALUE = logical(1), quietly = TRUE)))
  }
  print(vapply(X = packages, FUN = function(pkg) format(packageVersion(pkg = pkg)), FUN.VALUE = character(1)))
'

install_build() {
  local name=$1 revision=$2
  mkdir "$scratch/$name" "$scratch/$name-lib"
  git archive "$revision" | tar -xf - -C "$scratch/$name"
  R CMD INSTALL --preclean --library="$scratch/$name-lib" "$scratch/$name"
}
install_build baseline "$baseline"
install_build candidate "$candidate"

workers=1,2,4,8
cases=100k-25cols,100k-50cols,100k-100cols
for build in baseline candidate; do
  printf '\nDefault block sizes, %s build, %s requested workers\n' "$build" "$workers"
  R_LIBS="$scratch/$build-lib:$R_LIBS" Rscript --vanilla \
    benchmark/compare.R "$build" "$workers" "$scratch/$build.rds" "$reps" "$cases" fit
done

printf '\nVerified before/after comparison, baseline -> candidate\n'
Rscript --vanilla benchmark/compare-results.R "$scratch/baseline.rds" "$scratch/candidate.rds"

printf '\nCandidate-only block-size sweep, previous rule (0 MiB) and fixed memory targets\n'
for method in LINPACK LAPACK FAST; do
  R_LIBS="$scratch/candidate-lib:$R_LIBS" Rscript --vanilla \
    benchmark/block-size.R 100000 "$reps" "$workers" 0,.75,1,1.25,1.5,2 "$method"
done
