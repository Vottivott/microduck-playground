#!/bin/bash
# Paired screen of undocking strategies (undock_strategies.py) with the released policies: strategy_screen.sh LIST
# LIST: lines "name|strategy" (an empty strategy = the released undocking). Every strategy runs from the same docked
# starts: one trial per seed (SEEDS, default 101..130) in each cell (CELLS, GEOM_F<N>d<mm>, the geometries of
# strategy_env.sh). Results: ROOT/<name>/<cell>_<seed>.json (ROOT default runs_strat, relative to here); PAR processes at
# once (default 90); EXTRA: more swing_trials arguments for every run (they override the cell's, e.g.
# EXTRA="--seat_mu 0.25").
D=$(cd $(dirname $0) && pwd); source $D/strategy_env.sh
LIST=$1; CELLS=${CELLS:-"GBF_F4d1.0 GBR6_F4d1.0 GBR6_F4d0.3 GBR12_F4d1.0 GBF_F12d0.3 GBF_F8d1.0 GBC17_F4.07d0.6"}
SEEDS=${SEEDS:-$(seq 101 130)}
R=${ROOT:-runs_strat}; [[ $R = /* ]] || R=$D/$R
jobs() { while IFS="|" read -r name strat _; do [ -z "$name" ] && continue; mkdir -p $R/$name
  for cell in $CELLS; do g=${cell%%_*}; r=${cell#*_F}; f=${r%%d*}; d=${r#*d}
    for s in $SEEDS; do echo "$R/$name/${cell}_$s|${G[$g]} --mag_model real --mag $f --mag_d50 $d --seeds $s --n 1 --strategy=$strat $EXTRA"; done
  done; done < $LIST; }
jobs | xargs -d '\n' -P ${PAR:-90} -I{} bash -c 'IFS="|" read -r out args <<< "$1"; [ -s "$out.json" ] && exit 0
  cd $REPO && $PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT $args --out "$out.json" > "$out.log" 2>&1' _ {}
echo ALL_DONE
