#!/bin/bash
# eval_routine.sh ONNX|schedule OUTDIR [SEEDS]: the whole routine under the runtime's rules (--runtime all: skill windows,
# robotd's targets): dock from a wide start, rest on the docking policy, undock (the trained policy: 4 s at 5 cm/s; or the
# released one on the recommended schedule), pause on the sitstand's seat, stand up, walk off. 4.07 N / d50 0.6.
D=$(cd $(dirname $0) && pwd); POL=$1; OUT=$(realpath -m $2); SEEDS=${3:-$(seq 2001 2120)}; source $D/../sim/strategy_env.sh
S="start=7,scoot=20,a_nod=0.3:1.0,neck=-0.39,ramp=0.5,rock=0.5:1.0:-0.08,vx=0.08,final=3:0.05,still=1.5"
if [ "$POL" = schedule ]; then PA="--routine_set still_on=seat --strategy=$S"
else PA="--routine_set still_on=seat --strategy=vx=0.05,scoot=4,still=1.5 --undock $POL"; fi
mkdir -p $OUT; for s in $SEEDS; do echo $s; done | xargs -P ${PAR:-60} -I{} bash -c 'cd $REPO && [ -s "'$OUT'/s{}.json" ] || $PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT '"${G[GBC17]}"' --mag_model real --mag 4.07 --mag_d50 0.6 --seeds {} --n 1 --wide_starts --routine --routine_params robot --runtime all '"$PA"' --out "'$OUT'/s{}.json" > "'$OUT'/s{}.log" 2>&1'
$PY - $OUT <<'PY'
import glob, json, sys, numpy as np
R = [json.load(open(f))["results"][0] for f in sorted(glob.glob(sys.argv[1] + "/s*.json"))]
d = [r for r in R if r["docked"]]; rel = [r for r in d if r.get("release_s") is not None]
ok = [r for r in rel if r.get("stood") and r.get("walked")]
print(f"{sys.argv[1].split('/')[-1]}: {len(R)} trials, docked {len(d)}, released {len(rel)} (median {np.median([r['release_s'] for r in rel]) if rel else float('nan'):.2f} s), "
      f"stood + walked off {len(ok)}; hood F p90 {np.percentile([r['scoot_max_hood_force'] for r in d], 90):.0f}, scoot yaw median {np.median([r['scoot_max_yaw'] for r in d]):.1f}")
PY
