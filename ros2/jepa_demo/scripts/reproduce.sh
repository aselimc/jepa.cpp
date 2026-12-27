#!/usr/bin/env bash
# Repeat the published runs. Source ROS 2 and the workspace first, and install ../requirements.txt.
#
#   reproduce.sh evaluate cube          all 50 tasks, prints how many were solved
#   reproduce.sh evaluate ant 0 1 2     only these
#   reproduce.sh film ant 0 1           record these as OUT/ant.mp4 (needs ffmpeg)
#   reproduce.sh join OUT/a.mp4 ...     one video OUT/demo.mp4 and a short loop OUT/demo.webp of the given ones
#
# Environment: OUT (default ./jepa_demo_out), THREADS (default 4). The models are downloaded to OUT.
# The planner's noise has a fixed seed, so a run repeats on the same machine. Another CPU, thread count or OpenGL
# driver changes the last digits, and with them now and then the outcome of a single task.
set -euo pipefail

OUT=${OUT:-$PWD/jepa_demo_out}
export MUJOCO_GL=${MUJOCO_GL:-egl}
REPO=https://huggingface.co/jepacpp/h-jepa-GGUF/resolve/fb5f6e0c8b68d2c9172d7a2d88df426eeeca1439
usage() { sed -n '2,12s/^# \{0,1\}//p' "$0"; exit 1; }

model() {
    local sha
    case $1 in
        cube) sha=298bad8a93217c6a82a0c4cf427f07797c7526909d8368f09e5f910a79eb3bb5 ;;
        ant)  sha=206871efa110c2be704013265e2120a070eac1b0b9ca293b49d1f0ce4bf8d767 ;;
        *)    usage ;;
    esac
    MODEL=$OUT/$1_hjepa_l3-seed42-f16.gguf
    [ -f "$MODEL" ] || { curl -fL --retry 5 -o "$MODEL.part" "$REPO/$1/$(basename "$MODEL")" && mv "$MODEL.part" "$MODEL"; }
    echo "$sha  $MODEL" | sha256sum -c --quiet
}

run() {   # task video episodes...
    local task=$1 video=$2; shift 2
    [ $# -gt 0 ] || set -- $(seq 0 49)
    model "$task"
    ros2 launch jepa_demo task.launch.py task:="$task" model:="$MODEL" threads:="${THREADS:-4}" ${video:+video:="$video"} \
        episodes:="[$(IFS=,; echo "$*")]" 2>&1 | tee "$OUT/$task.log" | grep --line-buffered -E 'solved|\[ERROR\]|malformed|no plan'
}

[ $# -ge 2 ] || usage
mkdir -p "$OUT"
command=$1; shift
case $command in
    evaluate) task=$1; shift; run "$task" "" "$@" ;;
    film)     task=$1; shift; run "$task" "$OUT/$task.mp4" "$@" ;;
    join)
        list=$(mktemp); trap 'rm -f "$list"' EXIT
        for f in "$@"; do printf "file '%s'\n" "$(realpath "$f")"; done > "$list"
        ffmpeg -y -loglevel error -f concat -safe 0 -i "$list" -c copy -movflags +faststart "$OUT/demo.mp4"
        ffmpeg -y -loglevel error -i "$OUT/demo.mp4" -vf "fps=12,scale=800:-1:flags=lanczos" -c:v libwebp_anim -q:v 60 -loop 0 "$OUT/demo.webp"
        ls -l "$OUT/demo.mp4" "$OUT/demo.webp" ;;
    *) usage ;;
esac
