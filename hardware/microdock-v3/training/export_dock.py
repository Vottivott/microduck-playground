"""The MicroDock v3 egg dock as the training scene's dock (mjlab entity), cut from the CPU simulation's own compiled scene
(../sim/swing_trials.py --design flex, the hood's springs, GB's tip and plug and the v3
pair's 1.71 mm socket: the FlexDock parameters of a run's --save pickle), so the training sees the same hood:

  dock.xml          a fixed-base entity: its root body "dock" holds the dock's static parts (the world's meshes: the base
                    plate, the egg's face; not the floor), and the "hood" body hangs from it on its six joints as the CPU
                    simulation has them (the sideways and lift slides on their springs and stops; back/out and the three
                    tilts held by soft joint equalities about the stage's pivot), with its contact geoms (the funnel's and
                    the hood's meshes, the cup's and the face's boxes) and its sites (adapter_face, cable_exit). Massless
                    geoms; the hood's mass and inertia as compiled.
  robot_extra.json  what the CPU simulation does to the robot's trunk_base (dock.modify_robot): the geoms it moves (the
                    battery, lowered by bat_drop: the duck sits on it) and the ones it adds (the shells' hood-contact
                    copies, the back panel, the power button, the tip's two blocks: massless, priority 1 as
                    docking_seated.seat_friction sets every robot collision geom), and its tip_face site.
  dock_meta.json    the magnet's and the cable's parameters, the sites' offsets in their bodies, the solver options.

  python export_dock.py RUN.pkl OUT_DIR

Contact filters are kept: robot <-> dock meshes on bit 1, the tip's blocks <-> the hood (cup, face, funnel) on bit 4.
"""
import json, math, os, pickle, sys
import numpy as np, mujoco
SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim")
PKL, OUT = sys.argv[1:3]; sys.argv = sys.argv[:1]
sys.path.insert(0, SIM)
import swing_trials as st

H = pickle.load(open(PKL, "rb"))
p = st.flexdock.FlexDock(**H["p"]); st.P[0] = p
dk, ROBOT_DIR = st.dk, st.ds.dg.ROBOT_DIR
m = dk.modify_robot(dk.build_scene(p, ROBOT_DIR), p).compile()
plain = mujoco.MjSpec.from_file(os.path.join(ROBOT_DIR, "robot_groundcontact.xml")).compile()
tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base"); hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hood")
robot = set()
for b in range(m.nbody):
    c = b
    while c not in (0, tb): c = m.body_parentid[c]
    if c == tb: robot.add(b)
assert m.body_parentid[hb] == 0 and set(range(1, m.nbody)) - robot == {hb}, "one dock body: the hood"
os.makedirs(OUT, exist_ok=True)

s = mujoco.MjSpec(); s.modelname = "microdock_v3"
root = s.worldbody.add_body(name="dock")                      # the entity's fixed base (mjlab welds it to the world)
meshes = {}
def mesh_of(g):
    mid = int(m.geom_dataid[g]); name = m.mesh(mid).name
    if name not in meshes:
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]; f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        s.add_mesh(name=name, uservert=m.mesh_vert[v0:v0 + nv].ravel().tolist(), userface=m.mesh_face[f0:f0 + nf].ravel().tolist())
        meshes[name] = mid
    return name
def copy_geom(body, g):
    kw = dict(name=m.geom(g).name or f"dock_geom_{g}", type=mujoco.mjtGeom(int(m.geom_type[g])), size=m.geom_size[g].copy(),
              pos=m.geom_pos[g].copy(), quat=m.geom_quat[g].copy(), contype=int(m.geom_contype[g]), conaffinity=int(m.geom_conaffinity[g]),
              condim=int(m.geom_condim[g]), friction=m.geom_friction[g].copy(), solref=m.geom_solref[g].copy(), solimp=m.geom_solimp[g].copy(),
              margin=float(m.geom_margin[g]), gap=float(m.geom_gap[g]), priority=int(m.geom_priority[g]), solmix=float(m.geom_solmix[g]),
              rgba=m.geom_rgba[g].copy(), mass=0.0)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH: kw["meshname"] = mesh_of(g)
    body.add_geom(**kw)
n_static = 0
for g in range(m.ngeom):                                      # the static parts (not the floor, not visual-only)
    if m.geom_bodyid[g] != 0 or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0): continue
    copy_geom(root, g); n_static += 1
hood = root.add_body(name="hood", pos=m.body_pos[hb].copy(), quat=m.body_quat[hb].copy(), mass=float(m.body_mass[hb]),
                     ipos=m.body_ipos[hb].copy(), iquat=m.body_iquat[hb].copy(), inertia=m.body_inertia[hb].copy(), explicitinertial=True)
jn = []
for j in range(m.njnt):
    if m.jnt_bodyid[j] != hb: continue
    d, q = m.jnt_dofadr[j], m.jnt_qposadr[j]
    hood.add_joint(name=m.joint(j).name, type=mujoco.mjtJoint(int(m.jnt_type[j])), axis=m.jnt_axis[j].copy(), pos=m.jnt_pos[j].copy(),
                   range=m.jnt_range[j].copy(), limited=mujoco.mjtLimited.mjLIMITED_TRUE if m.jnt_limited[j] else mujoco.mjtLimited.mjLIMITED_FALSE,
                   stiffness=[float(m.jnt_stiffness[j]), 0.0, 0.0], springref=float(m.qpos_spring[q]), damping=[float(m.dof_damping[d]), 0.0, 0.0],
                   armature=float(m.dof_armature[d]), frictionloss=float(m.dof_frictionloss[d]),
                   solref_limit=m.jnt_solref[j].copy(), solimp_limit=m.jnt_solimp[j].copy())
    jn.append(m.joint(j).name)
n_hood = 0
for g in range(m.ngeom):
    if m.geom_bodyid[g] == hb and not (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0): copy_geom(hood, g); n_hood += 1
for si in range(m.nsite):
    if m.site_bodyid[si] == hb: hood.add_site(name=m.site(si).name, pos=m.site_pos[si].copy(), quat=m.site_quat[si].copy(), size=[0.001, 0.001, 0.001])
for e in range(m.neq):                                        # the hood's soft joint equalities (back/out, the tilts)
    assert m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] == -1
    s.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=m.joint(int(m.eq_obj1id[e])).name,
                   data=m.eq_data[e].copy(), solref=m.eq_solref[e].copy(), solimp=m.eq_solimp[e].copy(), active=bool(m.eq_active0[e]))
xml = s.to_xml()
open(os.path.join(OUT, "dock.xml"), "w").write(xml)

# what modify_robot does to the robot (dock.modify_robot: the battery lowered, the shells' hood-contact copies, the back
# panel, the button and the tip), as the trunk's geoms before (the plain model's) and after: moved ones by mesh, added ones
# in order (unnamed mesh copies by their mesh); every robot collision geom has priority 1 (docking_seated.seat_friction)
tb_p = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
gp = [g for g in range(plain.ngeom) if plain.geom_bodyid[g] == tb_p]; gm = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb]
assert len(gm) > len(gp) and all(m.geom_type[a] == plain.geom_type[b] for a, b in zip(gm, gp)), "the trunk's own geoms first, in order"
mesh_name = lambda mod, g: mod.mesh(int(mod.geom_dataid[g])).name if mod.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None
moved = []
for a, b in zip(gm, gp):
    if np.abs(m.geom_pos[a] - plain.geom_pos[b]).max() > 1e-7:
        moved.append(dict(mesh=mesh_name(plain, b), dpos=(m.geom_pos[a] - plain.geom_pos[b]).tolist()))
extra = []
for g in gm[len(gp):]:
    extra.append(dict(name=m.geom(g).name, body="trunk_base", type=int(m.geom_type[g]), mesh=mesh_name(m, g), size=m.geom_size[g].tolist(),
                      pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(), contype=int(m.geom_contype[g]), conaffinity=int(m.geom_conaffinity[g]),
                      condim=3, friction=m.geom_friction[g].tolist(), solref=m.geom_solref[g].tolist(), solimp=m.geom_solimp[g].tolist(),
                      margin=float(m.geom_margin[g]), gap=float(m.geom_gap[g]), priority=1, group=int(m.geom_group[g]), rgba=m.geom_rgba[g].tolist()))
assert not [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot and m.geom_bodyid[g] != tb and m.geom(g).name and
            m.geom(g).name not in {plain.geom(k).name for k in range(plain.ngeom)}], "modify_robot only touches the trunk"
def site(name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
    return dict(body=m.body(m.site_bodyid[i]).name, pos=m.site_pos[i].tolist(), quat=m.site_quat[i].tolist())
json.dump(dict(geoms=extra, moved=moved, sites={"tip_face": site("tip_face")}), open(os.path.join(OUT, "robot_extra.json"), "w"), indent=1)
d0 = mujoco.MjData(m); mujoco.mj_forward(m, d0)
cx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cable_exit")
tf = p.tip_front if len(getattr(p, "tip_front", ())) == 3 else (p.tip_w, p.tip_h)
meta = dict(source=dict(pkl=os.path.abspath(PKL), sim=SIM), flexdock=H["p"], joints=jn,
            hood_body_pos=m.body_pos[hb].tolist(), hood_body_quat=m.body_quat[hb].tolist(),
            sites=dict(tip_face=site("tip_face"), adapter_face=site("adapter_face"), cable_exit=site("cable_exit")),
            magnet=dict(face_w_mm=float(tf[0]), face_h_mm=float(tf[1]), corner_in_mm=(1.5, 1.2), cut_mm=6.0, pull_range_mm=(-4.0, 6.0),
                        lat_mm=float(dk.MAG_LAT), k_center=float(dk.MAG_K)),
            cable=dict(k=float(p.cable_k), pre=list(map(float, p.cable_pre)), exit_rest=d0.site_xpos[cx].tolist()),
            connected=dict(x_mm=(-4.0, 2.0), lat_mm=2.5),
            options=dict(timestep_cpu_sim=0.005, iterations=int(m.opt.iterations), cone=int(m.opt.cone), integrator=int(m.opt.integrator)))
json.dump(meta, open(os.path.join(OUT, "dock_meta.json"), "w"), indent=1, default=float)

chk = mujoco.MjSpec.from_string(xml).compile()                # the exported hood against the CPU simulation's
dc = mujoco.MjData(chk); mujoco.mj_forward(chk, dc)
cg = {chk.geom(g).name: g for g in range(chk.ngeom)}; worst = 0.0
for g in range(m.ngeom):
    if m.geom_bodyid[g] in robot or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE: continue
    k = cg[m.geom(g).name or f"dock_geom_{g}"]
    worst = max(worst, float(np.abs(dc.geom_xpos[k] - d0.geom_xpos[g]).max()), float(np.abs(dc.geom_xmat[k] - d0.geom_xmat[g]).max()))
print(f"dock.xml: {n_static} static + {n_hood} hood geoms, {len(meshes)} meshes, joints {jn}, {m.neq} equalities; robot extras "
      f"{[e['name'] or e['mesh'] for e in extra]}, moved {moved}; geom poses vs the CPU simulation: worst {worst:.2e}")
