#!/bin/bash
# eval_check.sh ONNX|schedule OUTDIR [KS]: the undocking as the runtime runs it (4 s at 5 cm/s, 1.5 s paused on the
# sit/stand's seat, stand up, walk off; robotd's targets, the start seeded from the pose; or schedule: the released
# scoot_undock on undock_strategies' RECOMMENDED schedule) from the spawn library's docked states KS
# (default 0..199), at the magnet's pull MAGS (default 4.07 6 8 10 12 15 18 N; 6 N fades slowly, d50 1.0 mm, the rest
# 0.6 mm) and the servos' current limits LIMITS (default 1.75: the XL330 as shipped, and 1.0: robotd's limit, which
# ROBOTIS's impact guard firmware enforces). Results: OUTDIR/f<N>_i<A>/k<state>.json; then summ_check.py OUTDIR.
D=$(cd $(dirname $0) && pwd); source $D/../sim/strategy_env.sh
POL=$1; [ "$POL" != schedule ] && POL=$(realpath $POL); OUT=$(realpath -m $2); KS=${3:-$(seq 0 199)}; SPAWNS=${SPAWNS:-$D/spawns_v3.npz}
S="start=7,scoot=20,a_nod=0.3:1.0,neck=-0.39,ramp=0.5,rock=0.5:1.0:-0.08,vx=0.08,final=3:0.05,still=1.5"
if [ "$POL" = schedule ]; then PA="--routine_set still_on=seat --strategy=$S --runtime undock"
else PA="--routine_set kyaw=0.0,still_on=seat --strategy=vx=0.05,scoot=4,still=1.5 --runtime undock --runtime_cfg window=4.0 --undock $POL"; fi
run() {  # MAG D50 LIMIT
  local o=$OUT/f${1}_i$3; mkdir -p $o
  for k in $KS; do echo $k; done | MICRODOCK_MAX_CURRENT=$3 xargs -P ${PAR:-40} -I{} bash -c 'cd $REPO && [ -s "'$o'/k{}.json" ] || $PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT '"${G[GBC17]}"' --mag_model real --mag '$1' --mag_d50 '$2' --seeds 1 --n 1 --out_mm 1000 --routine --routine_params robot '"$PA"' --from_spawn '$SPAWNS':{} --out "'$o'/k{}.json" > "'$o'/k{}.log" 2>&1'
}
for A in ${LIMITS:-1.75 1.0}; do for M in ${MAGS:-4.07 6 8 10 12 15 18}; do
  [ "$M" = 6 ] && run 6.0 1.0 $A || run $M 0.6 $A
done; done
$PY $D/summ_check.py $OUT
