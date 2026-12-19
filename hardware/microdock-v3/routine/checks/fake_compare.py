"""compare.py LOG TRACK: the client's estimate (its step lines) against the fake's true pose, by wall time."""
import json, sys, bisect
L = [json.loads(l) for l in open(sys.argv[1])]; T = [json.loads(l) for l in open(sys.argv[2])]
tw = [t["wall"] for t in T]
def wrap(a): return (a + 180) % 360 - 180
last = None
for e in L:
    if e.get("event") == "mark":
        i = min(bisect.bisect_left(tw, e["t"]), len(T) - 1); t = T[i]
        print(f"MARK {e['name']:11s} est {e['pose']}  true [{t['x']}, {t['y']}, {t['yaw']}]")
    if e.get("event") != "step" or e.get("pose") is None: continue
    if last and e["phase"] == last and e["k"] % 25: continue
    last = e["phase"]; i = min(bisect.bisect_left(tw, e["t"]), len(T) - 1); t = T[i]
    x, y, yaw = e["pose"]
    print(f"{e['phase']:8s} k {e['k']:4d}  est {x:6.1f} {y:6.1f} {yaw:6.1f}  true {t['x']:6.1f} {t['y']:6.1f} {t['yaw']:6.1f}  err {x - t['x']:5.1f} {y - t['y']:5.1f} {wrap(yaw - t['yaw']):5.1f}  {t['policy']}")
