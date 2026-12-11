#!/bin/zsh
# ANE experiment: power per configuration with powermetrics (needs sudo for powermetrics only).
#
#   zsh tools/coreml_power.sh [MODEL] [WxH] [FPS] [SECONDS]      (defaults: medium 1920x1080 30 30)
#
# Phases, each SECONDS long with powermetrics sampling every second:
#   idle         nothing running (baseline)
#   metal        VSR on the Metal engine, paced at FPS
#   ane          VSR on the Core ML hybrid (U-Net body on the ANE, prep and head on Metal)
# Prints mean CPU / GPU / ANE / combined power per phase, power above idle, and the energy per
# frame above idle (mJ). Run from native-benchmark/ after `make coreml`; close other GPU work.
set -euo pipefail
MODEL=${1:-medium}
SIZE=${2:-1920x1080}
FPS=${3:-30}
SECS=${4:-30}
BIN=./build/vsr-bench
OUT=build/power
mkdir -p $OUT
[[ -x $BIN ]] || { echo "build first: make && make coreml" >&2; exit 2; }
sudo -v

sample() {   # phase-name, command...
  local name=$1; shift
  local log=$OUT/$name.txt
  sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 1000 -n $((SECS)) > $log 2>/dev/null &
  local pm=$!
  sleep 1
  if (( $# > 0 )); then "$@" > $OUT/$name.run.txt; else sleep $SECS; fi
  wait $pm
}

sample idle
sample metal $BIN --coreml d3 --coreml-sustain metal --model $MODEL --input $SIZE --vsr-fps $FPS --seconds $SECS
sample ane   $BIN --coreml d3 --coreml-sustain ane   --model $MODEL --input $SIZE --vsr-fps $FPS --seconds $SECS

python3 - "$OUT" "$FPS" <<'EOF'
import re, sys, pathlib
out, fps = pathlib.Path(sys.argv[1]), float(sys.argv[2])
keys = {"CPU": r"^CPU Power: (\d+) mW", "GPU": r"^GPU Power: (\d+) mW", "ANE": r"^ANE Power: (\d+) mW",
        "Combined": r"^Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW"}
def mean(phase):
    text = (out / f"{phase}.txt").read_text()
    return {k: (lambda v: sum(v) / len(v) if v else float("nan"))([int(x) for x in re.findall(p, text, re.M)])
            for k, p in keys.items()}
res = {p: mean(p) for p in ("idle", "metal", "ane")}
print(f"{'phase':6s} " + " ".join(f"{k:>10s}" for k in keys) + "   (mean mW)")
for p, v in res.items():
    print(f"{p:6s} " + " ".join(f"{v[k]:10.0f}" for k in keys))
for p in ("metal", "ane"):
    run = (out / f"{p}.run.txt").read_text().strip()
    m = re.search(r"\(([\d.]+) fps\)", run)
    real_fps = float(m.group(1)) if m else fps
    above = res[p]["Combined"] - res["idle"]["Combined"]
    print(f"{p}: {run}")
    print(f"  above idle {above:.0f} mW -> {above / real_fps:.1f} mJ per frame at {real_fps:.2f} fps")
EOF
