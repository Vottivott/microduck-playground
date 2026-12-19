"""eval_check.sh's verdict: python summ_check.py OUTDIR: per magnet and current limit, how many of the docked states got
off the magnet within the 4 s, and how many also stood up and walked off; the hood's peak contact force (90th percentile)."""
import glob, json, os, sys, numpy as np
for d in sorted(glob.glob(os.path.join(sys.argv[1], "f*_i*")), key=lambda p: (p.split("_i")[-1], float(p.split("/f")[-1].split("_")[0]))):
    R = [json.load(open(f))["results"][0] for f in sorted(glob.glob(d + "/k*.json"))]
    if not R: continue
    rel = [r["release_s"] for r in R if r["release_s"] is not None]
    ok = sum(r["release_s"] is not None and r["stood"] and r["walked"] for r in R)
    print(f"{os.path.basename(d):>12}: off the magnet {len(rel):3d}/{len(R)} (median {np.median(rel) if rel else float('nan'):.2f} s), "
          f"stood and walked off {ok:3d}/{len(R)}, hood F p90 {np.percentile([r['scoot_max_hood_force'] for r in R], 90):.0f} N")
