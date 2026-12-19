"""rt_drift.py ROOT LIST: per variant, docked; the pose at the stop; the turn's drift (after the turn minus at the stop,
dock frame mm) by the turn's direction; the turn's duration; after the sit."""
import json, glob, sys
import numpy as np
def wrap(a): return (a + 180) % 360 - 180
root = sys.argv[1]
for n in [l.split("|")[0] for l in open(sys.argv[2]) if l.strip()]:
    R = [json.load(open(f))["results"][0] for f in sorted(glob.glob(f"{root}/{n}/*.json"))]
    if not R: continue
    dk = sum(r["docked"] for r in R); st = np.array([r["at_stop"][:2] for r in R])
    dr = np.array([np.subtract(r["after_turn"][:2], r["at_stop"][:2]) for r in R]); ts = np.array([r.get("turn_s", 0) for r in R])
    sy = np.array([r["after_sit"][1] for r in R]); al = np.array([r.get("align_s", 0) for r in R])
    print(f"{n:12s} {dk:2d}/{len(R)}  stop y {st[:,1].mean():6.1f} ({st[:,1].std():4.1f})  "
          f"drift x {dr[:,0].mean():5.1f} ({dr[:,0].std():4.1f}) y {dr[:,1].mean():5.1f} ({dr[:,1].std():4.1f})  turn {ts.mean():3.1f}s ({ts.std():3.1f})  "
          f"after_sit y {sy.mean():6.1f} ({sy.std():4.1f}) [{sy.min():.0f}..{sy.max():.0f}]")
