"""eval_robust.sh's table: complete undockings (released, stood, walked off) per sim change. python summ_robust.py DIR [DIR ...]"""
import glob, json, os, sys
tops = sys.argv[1:]; rows = {}
for top in tops:
    for d in sorted(glob.glob(top + "/f*")):
        R = [json.load(open(f))["results"][0] for f in sorted(glob.glob(d + "/k*.json"))]
        ok = sum(r["release_s"] is not None and r["stood"] and r["walked"] for r in R)
        rows.setdefault(os.path.basename(d), {})[top] = f"{ok}/{len(R)}"
print(f"{'case':>16} " + " ".join(f"{os.path.basename(t):>12}" for t in tops))
for k in sorted(rows): print(f"{k:>16} " + " ".join(f"{rows[k].get(t, '-'):>12}" for t in tops))
