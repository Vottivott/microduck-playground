#!/bin/bash
# make_spawns.sh: docked states for the training's spawns: the routine docks the v3 pair (GBC17, 4.07 N, d50 0.6) with the
# robot's settings under the runtime's rules, holding 2 s; one --save pickle per seed (SEEDS, default 1001..1200)
D=$(cd $(dirname $0) && pwd); source $D/../sim/strategy_env.sh; mkdir -p $D/spawn_runs
SEEDS=${SEEDS:-$(seq 1001 1200)}
for s in $SEEDS; do echo $s; done | xargs -P ${PAR:-64} -I{} bash -c 'cd $REPO && [ -s "'$D'/spawn_runs/s{}.json" ] || $PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT '"${G[GBC17]}"' --mag_model real --mag 4.07 --mag_d50 0.6 --seeds {} --n 1 --wide_starts --routine --routine_params robot --runtime all --dock_only --save "'$D'/spawn_runs/s{}.pkl" --out "'$D'/spawn_runs/s{}.json" > "'$D'/spawn_runs/s{}.log" 2>&1'
echo DONE
