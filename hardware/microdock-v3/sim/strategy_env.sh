# Shared settings for the MicroDock v3's simulation runs (source it): where the robot model, the official policies and
# Python are, and the egg dock's hood and the v3 magnetic pair as measured. Set these for your machine:
#   MICRODUCK_RL_DIR      a checkout of pollen-robotics/microduck_rl at bae39f59 (develop): the robot model and
#                         scripts/infer_policy.py
#   MICRODUCK_POLICY_DIR  velstand.onnx and alpha_sitstand.onnx from huggingface.co/pollen-robotics/microduck-policies at
#                         revision 665ae4eb (velstand v8: the routine's walk was tuned on it; with today's v7 the
#                         simulated duck can turn round on the way in)
#   PY                    Python 3.12 with mujoco 3.10.0, numpy, onnxruntime, scipy, trimesh, shapely, rtree,
#                         manifold3d<4 and better-actuator-models (github.com/Rhoban/bam, branch mjlab_frictionloss)
_H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO=$(cd "$_H/../../.." && pwd)                       # the microduck-playground checkout
export MICRODUCK_RL_DIR=${MICRODUCK_RL_DIR:?set MICRODUCK_RL_DIR to a microduck_rl checkout at bae39f59}
export MICRODUCK_POLICY_DIR=${MICRODUCK_POLICY_DIR:?set MICRODUCK_POLICY_DIR to the official policies at revision 665ae4eb}
export PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MICRODUCK_ORT_THREADS=1
# The egg dock's hood on its spring stage (flexdock.py): the slides' stiffness and travel, its mass, its tilts.
export C="--k_y 67 --k_z 97 --z_neutral 5 --z_travel 15 --hood_mass 0.083 --x_solref 0.03"
export TILT="--k_rxyz 92.3,12.5,55.3 --rot_pivot=-12.5,0,136.5 --rot_solref 0.025,0.053,0.041"
# The magnetic tip and the hood's adapter with the goobay angle adapter behind it, and the cable's exit.
GB="--tip 3.2,11.2,6.8,1.65,11.85,7.6 --plug 8.11,12.91,14.27 --face_offset 0.80 --guide 11.8,7.4,0.25,0.1,1.35 --cable_out=-72.02,47.15,26.5"
declare -A G
G[GBF]="$GB"                                    # a flat adapter face
G[GBR6]="$GB --cup 11.3,6.9,0.6,0.3"            # a 0.6 mm rim round the face
G[GBR12]="$GB --cup 11.3,6.9,1.2,0.3"           # a 1.2 mm rim
G[GBC17]="$GB --cup 11.3,6.9,1.71,0.3"          # the v3 pair as measured: the tip sinks 1.71 mm into the adapter's socket
