#!/usr/bin/env bash
# The full local gate set, in one run: what CI runs, on this machine first.
#
# Run it from a checkout that nothing else is editing. The working tree may
# keep moving while the gates run if they run in a second worktree at a
# committed snapshot:
#
#   git worktree add --detach ../gMath-gates HEAD      # once
#   git -C ../gMath-gates checkout --detach <commit>   # each round
#   (cd ../gMath-gates && scripts/pre-push-gates.sh)
#
# Usage: scripts/pre-push-gates.sh [jobs] [seed]
#   jobs  compiler jobs (default 2: leaves room for a foreground build)
#   seed  base for the fresh seeds (default: seconds since the epoch)
#
# Prints one line per gate and `GATES-PASS` or `GATES-FAIL` at the end; the
# logs stay under target/gates/. Needs python3 with mpmath for the checkers.
set -u
cd "$(dirname "$0")/.."
J="${1:-2}"
SEED="${2:-$(date +%s)}"
LOG=target/gates
mkdir -p "$LOG"
FAIL=0
note() { echo "$1"; }
bad() { echo "FAIL: $1"; FAIL=1; }
run() { nice -n 19 "$@"; }

# --- default suite -----------------------------------------------------------
run cargo test -j"$J" --release --no-fail-fast > "$LOG/default.log" 2>&1
note "default: $(grep -E '^test result' "$LOG/default.log" | awk '{print $4"/"$6}' | tr '\n' ' ')"
grep -qE '^test result: FAILED|^error' "$LOG/default.log" && bad "default suite (see $LOG/default.log)"

# --- sample gates (verify/) --------------------------------------------------
( cd verify && CARGO_TARGET_DIR=../target/verify run cargo build -j"$J" --release --bins > "../$LOG/verify-build.log" 2>&1 ) || bad "verify build"
B=target/verify/release
gate() { # name, sampler args..., then "--", checker and its args
  local name="$1"; shift
  local sampler=() ; while [ "$1" != "--" ]; do sampler+=("$1"); shift; done; shift
  "$B/${sampler[0]}" "${sampler[@]:1}" > "$LOG/$name.tsv" 2> "$LOG/$name.sampler.err" || true
  if run python3 "verify/$1" "$LOG/$name.tsv" "${@:2}" > "$LOG/$name.out" 2> "$LOG/$name.err"; then
    note "$name: $(tail -1 "$LOG/$name.out")"
  else
    bad "$name: $(tail -1 "$LOG/$name.out") $(grep -m1 -E '^(FAIL|BOUND)' "$LOG/$name.err" | cut -c1-200)"
  fi
}
if timeout 1800 "$B/panic_sweep" "$SEED" 2000 > "$LOG/sweep.out" 2>/dev/null; then :; else bad "panic sweep did not finish in 30 minutes"; fi
if run python3 verify/check_panic_sweep.py "$LOG/sweep.out" > "$LOG/sweep.check" 2>&1; then note "panic sweep: $(tail -1 "$LOG/sweep.check")"; else bad "panic sweep: $(tail -1 "$LOG/sweep.check")"; fi
gate kernel           kernel_samples   "$((SEED + 1))" 300 -- check_kernel_samples.py 4
gate surface-pinned   surface_samples  20261210 300        -- check_surface_samples.py 4
gate surface-fresh    surface_samples  "$((SEED + 2))" 300 -- check_surface_samples.py 4
gate geometry-pinned  geometry_samples 20261210 300        -- check_geometry_samples.py 4
gate geometry-fresh   geometry_samples "$((SEED + 3))" 150 -- check_geometry_samples.py 4
gate fixed            fixed_samples    "$((SEED + 4))" 500 -- check_fixed_samples.py 4
gate decimal-pinned   decimal_samples  20261211 2000       -- check_decimal_samples.py
gate decimal-fresh    decimal_samples  "$((SEED + 5))" 2000 -- check_decimal_samples.py
gate ternary-pinned   ternary_samples  20261211 3000       -- check_ternary_samples.py
gate ternary-fresh    ternary_samples  "$((SEED + 6))" 3000 -- check_ternary_samples.py
gate ode-pinned       ode_samples      20261212 300        -- check_ode_samples.py
gate ode-fresh        ode_samples      "$((SEED + 7))" 300 -- check_ode_samples.py

# --- differential against the published releases, six profiles ----------------
for cfg in "compact" "realtime 10" "realtime 16" "embedded" "balanced" "scientific"; do
  set -- $cfg
  tag="$1${2:-}"
  dump="$PWD/differential/target/dd_$tag"
  rm -rf "$dump" && mkdir -p "$dump"
  ( cd differential
    if [ -n "${2:-}" ]; then export GMATH_FRAC_BITS="$2"; else unset GMATH_FRAC_BITS; fi
    GMATH_PROFILE="$1" GMATH_DIFF_DUMP="$dump" run cargo test -j"$J" --release --no-fail-fast > "../$LOG/diff_$tag.log" 2>&1 )
  judged="$(run python3 verify/check_differential_dump.py "$dump" 4 2>&1 | tail -1)"
  note "differential $cfg: $(grep -E '^test result' "$LOG/diff_$tag.log" | awk '{print $4"/"$6}' | tr '\n' ' ') $judged"
  grep -qE '^test result: FAILED|^error' "$LOG/diff_$tag.log" && bad "differential $cfg: $(grep -A1 'panicked at' "$LOG/diff_$tag.log" | grep -v 'panicked at\|^--' | head -1 | cut -c1-240)"
  case "$judged" in *", 0 not"*) ;; *) bad "differential dump $cfg: $judged" ;; esac
done
git checkout differential/Cargo.lock 2>/dev/null

# --- split and edge formats --------------------------------------------------
RUSTFLAGS="--cfg gmath_all_splits" CARGO_TARGET_DIR=target/splits run cargo test -j"$J" --release --features serde --no-fail-fast > "$LOG/splits.log" 2>&1
note "splits: $(grep -E '^test result' "$LOG/splits.log" | awk '{print $4"/"$6}' | tr '\n' ' ')"
grep -qE '^test result: FAILED|^error' "$LOG/splits.log" && bad "split formats"
RUSTFLAGS="--cfg gmath_edge_splits" CARGO_TARGET_DIR=target/edge run cargo test -j"$J" --release --no-fail-fast --test transcendentals --test decimal_canonical -- \
  wide_q64_validation:: ugod_promotion_validation:: float_boundary_validation:: operator_overflow_validation:: > "$LOG/edge.log" 2>&1
note "edge: $(grep -E '^test result' "$LOG/edge.log" | awk '{print $4"/"$6}' | tr '\n' ' ')"
grep -qE '^test result: FAILED|^error' "$LOG/edge.log" && bad "edge formats"

# --- builds and generated files ----------------------------------------------
run cargo check -j"$J" --lib --no-default-features > "$LOG/nostd.log" 2>&1 || bad "no_std build"
RUSTDOCFLAGS="-D warnings" run cargo doc -j"$J" --no-deps --lib > "$LOG/doc.log" 2>&1 || bad "rustdoc"
if [ -x target/tools/gen-public-api ] || rustc -O scripts/gen-public-api.rs -o target/tools/gen-public-api 2> "$LOG/gen.log"; then
  target/tools/gen-public-api > /dev/null 2>&1
  git diff --quiet -- PUBLIC_API.md || bad "PUBLIC_API.md is stale (regenerated: commit it)"
else
  bad "gen-public-api does not build"
fi
python3 scripts/gen_guarantees.py --check > "$LOG/guarantees.log" 2>&1 || bad "GUARANTEES.md: $(tail -1 "$LOG/guarantees.log")"
note "builds and generated files checked"

[ "$FAIL" = 0 ] && echo "GATES-PASS $(git rev-parse --short HEAD)" || echo "GATES-FAIL $(git rev-parse --short HEAD)"
exit "$FAIL"
