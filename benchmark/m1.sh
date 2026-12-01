#!/usr/bin/env bash
# Run from the performance branch with: bash benchmark/m1.sh > parglm-m1.Rout 2>&1
set -euo pipefail

qr_mode=
max_args=3
case "${1:-}" in
  --qr-floor|--qr-balance)
    qr_mode=${1#--}
    max_args=2
    shift
    ;;
esac
if [ "$#" -gt "$max_args" ]; then
  echo 'Usage: bash benchmark/m1.sh [REPS] [BASELINE_REV] [CANDIDATE_REV]' >&2
  echo '   or: bash benchmark/m1.sh {--qr-floor|--qr-balance} [REPS] [CANDIDATE_REV]' >&2
  exit 2
fi
reps=${1:-5}
if [[ ! "$reps" =~ ^[0-9]+$ ]] || [ "$reps" -lt 3 ]; then
  echo 'Supply at least three repetitions per setting.' >&2
  exit 2
fi

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
if [ -n "$qr_mode" ]; then
  candidate=$(git rev-parse --verify "${2:-HEAD}^{commit}")
else
  baseline=$(git rev-parse --verify "${2:-6f09353d21219910f498317a88cedd18f14a5ee2}^{commit}")
  candidate=$(git rev-parse --verify "${3:-HEAD}^{commit}")
  if [ "$baseline" = "$candidate" ]; then
    echo 'Supply different baseline and candidate revisions.' >&2
    exit 2
  fi
  printf 'Baseline:  %s\n' "$baseline"
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/parglm-m1.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/deps"
export R_LIBS="$scratch/deps${R_LIBS:+:$R_LIBS}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1

printf 'Candidate: %s\nRepetitions per setting: %s\n' "$candidate" "$reps"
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
if [ -z "$qr_mode" ]; then
  install_build baseline "$baseline"
fi
install_build candidate "$candidate"

workers=1,2,4,8
if [ -n "$qr_mode" ]; then
  rows=100000
  cols=25,50,100
  if [ "$qr_mode" = qr-balance ]; then
    rows=40003,160003
    cols=25,40,50,60,100
    workers=4,8
  fi
  printf '\nCandidate-only %s at %s rows, %s columns and %s requested workers\n' \
    "$qr_mode" "$rows" "$cols" "$workers"
  for method in LINPACK LAPACK; do
    R_LIBS="$scratch/candidate-lib:$R_LIBS" Rscript --vanilla \
      benchmark/block-size.R "$rows" "$reps" "$workers" "$qr_mode" "$method" "$cols"
  done
  exit 0
fi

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
