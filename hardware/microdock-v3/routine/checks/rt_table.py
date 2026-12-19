"""rt_table.py ROOT... : per root, strategy and cell: docked, out of the dock (released while scooting, 60 mm or more),
walked off, of 30 starts."""
import json, glob, sys, collections
for root in sys.argv[1:]:
    for strat in ("base", "open"):
        T = collections.defaultdict(collections.Counter)
        for f in sorted(glob.glob(f"{root}/{strat}/*.json")):
            cell = f.split("/")[-1][:-5].rsplit("_", 1)[0]; r = json.load(open(f))["results"][0]
            c = T[cell]; c["n"] += 1; c["docked"] += bool(r["docked"])
            if "out_mm" in r:
                c["out"] += bool(r.get("release_s") is not None and r["out_mm"] >= 60); c["walked"] += bool(r.get("walked"))
        tot = collections.Counter()
        for cell in sorted(T):
            c = T[cell]; tot.update(c)
            print(f"{root:24s} {strat:5s} {cell:16s} docked {c['docked']:2d}/{c['n']}  out {c['out']:2d}  walked {c['walked']:2d}")
        print(f"{root:24s} {strat:5s} {'ALL':16s} docked {tot['docked']:3d}/{tot['n']}  out {tot['out']:3d}  walked {tot['walked']:3d}")
