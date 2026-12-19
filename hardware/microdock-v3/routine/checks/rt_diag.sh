#!/bin/bash
# Docking under Microduck's runtime's rules, one rule changed at a time: rt_diag.sh LIST
# LIST: lines "name|swing_trials arguments" (e.g. "nolp|--runtime all --runtime_cfg {\"legs_lp\":1,\"head_lp\":1}").
# Every variant docks only (--dock_only) from the same starts: one trial per seed (SEEDS, default 501..530) in the cell
# CELL (default GBC17_F4.07d0.6). Results: ROOT/<name>/<cell>_<seed>.json (ROOT default runs_rtdiag, relative to here);
# PAR at once (40).
D=$(cd $(dirname $0) && pwd); source $D/../../sim/strategy_env.sh
LIST=$1; CELL=${CELL:-GBC17_F4.07d0.6}; SEEDS=${SEEDS:-$(seq 501 530)}
R=${ROOT:-runs_rtdiag}; [[ $R = /* ]] || R=$D/$R
g=${CELL%%_*}; r=${CELL#*_F}; f=${r%%d*}; d=${r#*d}
jobs() { while IFS="|" read -r name extra; do [ -z "$name" ] && continue; mkdir -p $R/$name
  for s in $SEEDS; do echo "$R/$name/${CELL}_$s|${G[$g]} --mag_model real --mag $f --mag_d50 $d --seeds $s --n 1 --out_mm 1000 --routine --dock_only $extra"; done
  done < $LIST; }
jobs | xargs -d '\n' -P ${PAR:-40} -I{} bash -c 'IFS="|" read -r out args <<< "$1"; [ -s "$out.json" ] && exit 0
  cd $REPO && eval "$PY hardware/microdock-v3/sim/swing_trials.py --design flex $C $TILT $args --out \"$out.json\"" > "$out.log" 2>&1' _ {}
echo ALL_DONE
