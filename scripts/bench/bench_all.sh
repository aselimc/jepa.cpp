#!/usr/bin/env bash
# bench_all.sh — run tools/jepa-bench over every GGUF in models/gguf and regenerate docs/benchmarks.md.
#
#   scripts/bench/bench_all.sh [threads-list] [options]
#
#   threads-list   comma-separated thread counts, default "32" (e.g. "32,96")
#
#   --include-quants     also sweep the q4_*/q5_*/q6_k files (default: f32, f16, q8_0 only)
#   --only REGEX         only GGUF basenames matching this egrep pattern
#   --modes LIST         comma list out of encoder,head,predictor,lewm-step,lewm-rollout
#                        (default: every mode the file supports)
#   --frames LIST        override the encoder frame counts (default: per model, see below)
#   --repeat R           measured runs per config (default 3)
#   --warmup W           warmup runs per config (default 1)
#   --steps K            lewm-rollout steps (default 20)
#   --out DIR            where the per-run JSONs go (default tmp/bench)
#   --keep               do not delete existing JSONs in --out before the sweep
#   --note TEXT          free-text note stored in the run metadata (e.g. concurrent load)
#   --no-doc             do not regenerate docs/benchmarks.md at the end
#   --doc FILE           output document (default docs/benchmarks.md)
#   --results-json FILE  machine-readable summary committed with the docs
#                        (default tests/results/benchmarks.json; "" to skip)
#   -n / --dry-run       print the jepa-bench command lines and exit
#
# Encoder frame counts, when --frames is not given:
#   image families                    1
#   image+video (V-JEPA 2.1)          1 and min(jepa.enc.n_frames, 16)
#   video, jepa.enc.n_frames > 16     16 and jepa.enc.n_frames   (the fpc64 ViT-L: 2048 and 8192 tokens)
#   video otherwise                   min(jepa.enc.n_frames, 16)
#
# Every jepa-bench process writes one JSON holding one run per thread count; the generator
# (scripts/docs/gen_benchmarks_md.py) merges every JSON in --out into the document.
#
# This is the CPU half. GPU rows are keyed by device and accumulation precision rather than by
# thread count, so they have their own sweep and their own artifact: scripts/bench/bench_gpu.sh and
# tests/results/benchmarks-gpu.json.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="$ROOT/build/jepa-bench"
INFO="$ROOT/build/jepa-info"
GGUF_DIR="$ROOT/models/gguf"
OUT="$ROOT/tmp/bench"
DOC="$ROOT/docs/benchmarks.md"
RESULTS_JSON="$ROOT/tests/results/benchmarks.json"
# Only the stdlib is needed (metadata + scripts/docs/gen_benchmarks_md.py); the project venv is preferred
# when it exists so the sweep uses the same interpreter as the rest of the tooling.
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for cand in "$ROOT/.venv/bin/python" "$(command -v python3 || true)"; do
        if [ -x "$cand" ]; then PYTHON="$cand"; break; fi
    done
fi
[ -n "$PYTHON" ] || { echo "no python3 found (set PYTHON=...)" >&2; exit 1; }

THREADS="32"
INCLUDE_QUANTS=0
ONLY=""
MODES=""
FRAMES_OVERRIDE=""
REPEAT=3
WARMUP=1
STEPS=20
# V-JEPA 2-AC planning sweep: candidates on the batch axis, and the horizon of one CEM step.
AC_CANDIDATES="${AC_CANDIDATES:-1 16 64}"
AC_HORIZON="${AC_HORIZON:-2}"
KEEP=0
NOTE=""
GEN_DOC=1
DRY=0

if [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+(,[0-9]+)*$ ]]; then THREADS="$1"; shift; fi
while [ $# -gt 0 ]; do
    case "$1" in
        --include-quants) INCLUDE_QUANTS=1 ;;
        --only)      ONLY="$2"; shift ;;
        --modes)     MODES="$2"; shift ;;
        --frames)    FRAMES_OVERRIDE="${2//,/ }"; shift ;;
        --repeat)    REPEAT="$2"; shift ;;
        --warmup)    WARMUP="$2"; shift ;;
        --steps)     STEPS="$2"; shift ;;
        --out)       OUT="$2"; shift ;;
        --doc)       DOC="$2"; shift ;;
        --results-json) RESULTS_JSON="$2"; shift ;;
        --keep)      KEEP=1 ;;
        --note)      NOTE="$2"; shift ;;
        --no-doc)    GEN_DOC=0 ;;
        -n|--dry-run) DRY=1 ;;
        -h|--help)   sed -n '2,32p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 1 ;;
    esac
    shift
done

[ -x "$BENCH" ] || { echo "missing $BENCH — build first (cmake --build build -j 32)" >&2; exit 1; }
[ -x "$INFO"  ] || { echo "missing $INFO — build first" >&2; exit 1; }
[ -d "$GGUF_DIR" ] || { echo "missing $GGUF_DIR" >&2; exit 1; }

mkdir -p "$OUT"
if [ "$KEEP" = 0 ] && [ "$DRY" = 0 ]; then rm -f "$OUT"/*.json; fi

want_mode() { [ -z "$MODES" ] || [[ ",$MODES," == *",$1,"* ]]; }

# ---------------------------------------------------------------------------------------------
# metadata: box, toolchain, ggml commit, load at start/end
# ---------------------------------------------------------------------------------------------
# Everything the metadata needs is passed as argv (the heredoc delimiter is quoted, so the Python
# below is never re-expanded by the shell): a compiler banner or a --note carrying a quote, a
# backslash or a newline used to be spliced straight into the source and could break it — or, worse,
# execute. A failure here aborts the sweep: the tables are unusable without the box description.
write_meta() {  # $1 = "start" | "end"
    local cache="$ROOT/build/CMakeCache.txt"
    local llamafile ggml_commit cxx cpu cores mem
    llamafile=$(grep -m1 '^GGML_LLAMAFILE:BOOL=' "$cache" 2>/dev/null | cut -d= -f2)
    ggml_commit=$(git -C "$ROOT/ggml" rev-parse --short=8 HEAD 2>/dev/null || echo unknown)
    cxx=$(c++ --version 2>/dev/null | head -1)
    cpu=$(grep -m1 '^model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')
    cores=$(nproc)
    mem=$(grep -m1 MemTotal /proc/meminfo | awk '{printf "%.0f", $2/1048576}')
    "$PYTHON" - "$OUT/meta.json" "$1" "$cpu" "$cores" "$mem" "$cxx" "$ggml_commit" \
                 "${llamafile:-unknown}" "$THREADS" "$REPEAT" "$WARMUP" "$NOTE" <<'PY'
import json, os, sys, datetime
(path, phase, cpu, cores, mem, cxx, ggml_commit, llamafile,
 threads, repeat, warmup, note) = sys.argv[1:13]
meta = json.load(open(path)) if os.path.exists(path) else {}
meta.update({                       # the box/toolchain description, refreshed every run
    "cpu":            cpu,
    "cores":          int(cores),
    "mem_gb":         int(mem),
    "kernel":         os.uname().release,
    "compiler":       cxx,
    "ggml_commit":    ggml_commit,
    "ggml_llamafile": llamafile or "unknown",
})
# One entry per bench_all.sh invocation: --keep appends rather than replacing, so a document built
# from a 32-thread sweep plus a 96-thread one shows both, with the load each of them saw.
sessions = meta.setdefault("sessions", [])
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
load = open("/proc/loadavg").read().split()[0]
if phase == "start":
    sessions.append({"threads": threads, "repeat": int(repeat), "warmup": int(warmup),
                     "note": note, "start_utc": now, "loadavg_start": load})
elif sessions:
    sessions[-1]["end_utc"] = now
    sessions[-1]["loadavg_end"] = load
tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(meta, f, indent=2)
os.replace(tmp, path)
PY
    local rc=$?
    if [ "$rc" != 0 ]; then
        echo "meta.json ($1) failed with status $rc — aborting the sweep" >&2
        exit 1
    fi
}

# ---------------------------------------------------------------------------------------------
# one jepa-bench invocation
# ---------------------------------------------------------------------------------------------
# --ftype-label carries the type asked for at conversion time (the filename suffix). general.file_type
# is the most common stored tensor type, and a q4_k mix falls back to q4_0 wherever a row is not a
# multiple of the 256-element super-block — for the small models that is the majority of tensors, so
# the file reads as q4_0 and without this its rows would be labelled, and merged with, the real q4_0 ones.
run_bench() {  # $1 gguf  $2 label  $3 ftype  $4 mode  $5 tag  $6... extra args
    local gguf="$1" label="$2" ftype_label="$3" mode="$4" tag="$5"; shift 5
    local stem json
    stem="$(basename "$gguf" .gguf)"
    json="$OUT/${stem}__${mode}__${tag}__t${THREADS//,/_}.json"
    local cmd=("$BENCH" -m "$gguf" --mode "$mode" --label "$label" --ftype-label "$ftype_label"
               --threads "$THREADS" --repeat "$REPEAT" --warmup "$WARMUP" --steps "$STEPS"
               --json "$json" "$@")
    if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; return 0; fi
    echo "--- $stem  $mode  $tag  (threads $THREADS)" >&2
    if ! "${cmd[@]}"; then
        echo "!!! FAILED: $stem $mode $tag" >&2
        FAILURES=$((FAILURES + 1))
        FAILED_CONFIGS+=("$stem $mode $tag")
    fi
}

FAILURES=0
FAILED_CONFIGS=()
[ "$DRY" = 1 ] || write_meta start

shopt -s nullglob
for gguf in "$GGUF_DIR"/*.gguf; do
    base="$(basename "$gguf" .gguf)"
    ftype="${base##*-}"
    label="${base%-*}"
    case "$ftype" in
        f32|f16|q8_0) ;;
        q4_0|q4_1|q4_k|q5_0|q5_1|q5_k|q6_k) [ "$INCLUDE_QUANTS" = 1 ] || continue ;;
        *) echo "skipping $base (unrecognised ftype suffix '$ftype')" >&2; continue ;;
    esac
    if [ -n "$ONLY" ] && ! grep -Eq "$ONLY" <<<"$base"; then continue; fi

    info="$("$INFO" "$gguf" 2>/dev/null | head -40)"
    modality=$(echo "$info" | sed -n 's/^family: .*(modality \([a-z+]*\).*/\1/p')
    n_frames=$(echo "$info" | sed -n 's/.* frames=\([0-9]*\) chans.*/\1/p' | head -1)
    tubelet=$(echo "$info"  | sed -n 's/.* tubelet=\([0-9]*\) .*/\1/p' | head -1)
    pred_kind=$(echo "$info" | sed -n 's/^predictor: *kind=\([a-z]*\).*/\1/p')
    has_head=$(echo "$info" | grep -c '^head: *kind=')
    [ -n "$n_frames" ] || n_frames=1
    [ -n "$tubelet"  ] || tubelet=1

    # encoder frame counts
    if [ -n "$FRAMES_OVERRIDE" ]; then
        frame_list="$FRAMES_OVERRIDE"
    elif [ "$tubelet" = 1 ] && [ "$modality" = image ]; then
        frame_list="1"
    else
        base_T=$(( n_frames < 16 ? n_frames : 16 ))
        frame_list="$base_T"
        [ "$n_frames" -gt 16 ] && frame_list="$frame_list $n_frames"
        [ "$modality" = "image+video" ] && frame_list="1 $frame_list"
    fi

    if want_mode encoder; then
        for T in $frame_list; do
            run_bench "$gguf" "$label" "$ftype" encoder "T$T" --frames "$T"
        done
    fi
    if [ "$has_head" -gt 0 ] && want_mode head; then
        T=${frame_list##* }
        [ "$modality" = "image+video" ] && T=$(( n_frames < 16 ? n_frames : 16 ))
        run_bench "$gguf" "$label" "$ftype" head "T$T" --frames "$T"
    fi
    if [ "$pred_kind" = "masked" ] && want_mode predictor; then
        T=$(( n_frames < 16 ? n_frames : 16 ))
        run_bench "$gguf" "$label" "$ftype" predictor "T$T" --frames "$T"
    fi
    if [ "$pred_kind" = "lewm" ]; then
        want_mode lewm-step    && run_bench "$gguf" "$label" "$ftype" lewm-step    "F$(echo "$info" | sed -n 's/.*n_frames=\([0-9]*\).*/\1/p' | tail -1)"
        want_mode lewm-rollout && run_bench "$gguf" "$label" "$ftype" lewm-rollout "K$STEPS"
    fi
    # V-JEPA 2-AC: the planning shapes. K is the candidate count on the graph's batch axis, which is
    # what a CEM step scales with; the horizon is the reference planner's 2.
    if [ "$pred_kind" = "ac" ]; then
        for K in $AC_CANDIDATES; do
            want_mode ac         && run_bench "$gguf" "$label" "$ftype" ac         "K$K" --batch "$K"
            want_mode ac-rollout && run_bench "$gguf" "$label" "$ftype" ac-rollout "K$K" --batch "$K" --steps "$AC_HORIZON"
        done
    fi
done
shopt -u nullglob

[ "$DRY" = 1 ] && exit 0
write_meta end

echo >&2
if [ "$FAILURES" -gt 0 ]; then
    echo "$FAILURES config(s) failed — the document will be missing their rows:" >&2
    printf '  - %s\n' "${FAILED_CONFIGS[@]}" >&2
fi
echo "JSONs in $OUT" >&2

GEN_RC=0
if [ "$GEN_DOC" = 1 ]; then
    gen=("$PYTHON" "$ROOT/scripts/docs/gen_benchmarks_md.py" --bench-dir "$OUT"
         --ref-dir "$ROOT/tests/fixtures/ref" --parity "$ROOT/docs/parity.md" -o "$DOC")
    [ -z "$RESULTS_JSON" ] || gen+=(--results-json "$RESULTS_JSON")
    "${gen[@]}" || GEN_RC=$?
    [ "$GEN_RC" = 0 ] || echo "gen_benchmarks_md.py failed with status $GEN_RC" >&2
fi
[ "$FAILURES" = 0 ] && [ "$GEN_RC" = 0 ] || exit 1
exit 0
