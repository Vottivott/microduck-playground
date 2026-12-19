"""spawns_v3.npz from make_spawns.sh's pickles: every docked run's last frame (after its 2 s rest): the robot's root pose
in the dock's frame (the training places the dock at the env origin) and its joints by name, the hood's six joints, and
the tip's error to the adapter face (mm). Keys: root (N, 7: x y z, w x y z), joints (N, J), joint_names, hood (N, 6),
hood_names, tip_err (N, 3), seeds."""
import glob, json, os, pickle, sys
import numpy as np, mujoco
SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"); sys.argv = sys.argv[:1]; sys.path.insert(0, SIM)
import swing_trials as st
D = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(D, "spawn_runs", "s*.json"))):
    r = json.load(open(f))["results"][0]
    if r["docked"]: rows.append((int(os.path.basename(f)[1:-5]), r))
H0 = pickle.load(open(os.path.join(D, "spawn_runs", f"s{rows[0][0]}.pkl"), "rb"))
p = st.flexdock.FlexDock(**H0["p"]); st.P[0] = p
m = st.dk.modify_robot(st.dk.build_scene(p, st.ds.dg.ROBOT_DIR), p).compile(); d = mujoco.MjData(m)
jr = [j for j in range(m.njnt) if m.jnt_type[j] in (2, 3) and not m.joint(j).name.startswith("hood_")]
jh = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("hood_x", "hood_y", "hood_z", "hood_rz", "hood_ry", "hood_rx")]
fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint"); a0 = m.jnt_qposadr[fj]
R, J, HJ, E, S = [], [], [], [], []
for seed, r in rows:
    q = pickle.load(open(os.path.join(D, "spawn_runs", f"s{seed}.pkl"), "rb"))["qpos"][-1]
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    e = st.dk.tip_error(m, d)
    if not st.dk.connected(e): continue
    R.append(q[a0:a0 + 7]); J.append([q[m.jnt_qposadr[j]] for j in jr]); HJ.append([q[m.jnt_qposadr[j]] for j in jh]); E.append(e); S.append(seed)
np.savez(os.path.join(D, "spawns_v3.npz"), root=np.array(R), joints=np.array(J), joint_names=np.array([m.joint(j).name for j in jr]),
         hood=np.array(HJ), hood_names=np.array(["hood_x", "hood_y", "hood_z", "hood_rz", "hood_ry", "hood_rx"]), tip_err=np.array(E), seeds=np.array(S))
R = np.array(R); E = np.array(E); HJ = np.array(HJ)
print(f"{len(S)} docked states of {len(rows)} docked runs; trunk x {R[:,0].min()*1000:.1f}..{R[:,0].max()*1000:.1f} mm, y {R[:,1].min()*1000:.1f}..{R[:,1].max()*1000:.1f}, "
      f"z {R[:,2].min()*1000:.1f}..{R[:,2].max()*1000:.1f}; tip err x {E[:,0].min():.2f}..{E[:,0].max():.2f}; hood y {HJ[:,1].min()*1000:.1f}..{HJ[:,1].max()*1000:.1f} mm, z {HJ[:,2].min()*1000:.1f}..{HJ[:,2].max()*1000:.1f}")
print("joints", [m.joint(j).name for j in jr])
