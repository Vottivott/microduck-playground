#!/bin/bash
# eval_robust.sh ONNX|schedule OUTDIR [KS]: eval_check.sh's complete undocking (or schedule: the released scoot_undock on
# undock_strategies' RECOMMENDED schedule) under sim changes the training randomizes or doesn't model: the seat's friction
# 0.25 / 0.7, the battery at 7.0 / 8.2 V, the gearboxes' backlash (robot_groundcontact_backlash.xml), the fast-fading
# magnet (d50 0.3); 4.07 N and 8 N; states KS (default 0..99); the pause on the sitstand's seat. Then summ_robust.py OUTDIR.
D=$(cd $(dirname $0) && pwd); POL=$1; [ "$POL" != schedule ] && POL=$(realpath $POL); OUT=$(realpath -m $2); KS=${3:-$(seq 0 99)}; source $D/../sim/strategy_env.sh
S="start=7,scoot=20,a_nod=0.3:1.0,neck=-0.39,ramp=0.5,rock=0.5:1.0:-0.08,vx=0.08,final=3:0.05,still=1.5"
if [ "$POL" = schedule ]; then PA="--routine_set still_on=seat --strategy=$S --runtime undock"
else PA="--routine_set kyaw=0.0,still_on=seat --strategy=vx=0.05,scoot=4,still=1.5 --runtime undock --runtime_cfg window=4.0 --undock $POL"; fi
run() {  # NAME MAG D50 EXTRA [ENV]
  mkdir -p $OUT/$1; for k in $KS; do echo $k; done | xargs -P ${PAR:-25} -I{} env $5 bash -c 'cd $REPO && [ -s "'$OUT/$1'/k{}.json" ] || $PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT '"${G[GBC17]}"' --mag_model real --mag '$2' --mag_d50 '$3' --seeds 1 --n 1 --out_mm 1000 --routine --routine_params robot '"$PA"' '"$4"' --from_spawn '${SPAWNS:-$D/spawns_v3.npz}':{} --out "'$OUT/$1'/k{}.json" > "'$OUT/$1'/k{}.log" 2>&1'
}
for M in 4.07 8.0; do
  run f${M}_mu0.25 $M 0.6 "--seat_mu 0.25" & run f${M}_mu0.7 $M 0.6 "--seat_mu 0.7" & run f${M}_v7.0 $M 0.6 "--vin 7.0" &
  run f${M}_v8.2 $M 0.6 "--vin 8.2" & run f${M}_backlash $M 0.6 "" MICRODOCK_ROBOT_XML=robot_groundcontact_backlash.xml & run f${M}_d0.3 $M 0.3 "" & wait
done
