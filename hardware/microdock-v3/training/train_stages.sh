#!/usr/bin/env bash
# train_stages.sh STAGE: how microduck-undock was trained, one stage per call, in a checkout of
# pollen-robotics/microduck_rl at bae39f59 with undock_hood.patch applied (run it from there). Each stage resumes from a
# checkpoint, START (a .pt); the three are on huggingface.co/HannesVonEssen/microduck-undock, in training/. The magnet's
# stages (MICRODUCK_UH_F) are absolute iterations: a resumed run restores the iteration and the environment's step
# counter from the checkpoint, and counts the checkpoint's iteration again (from model_2300.pt, 701 iterations end at
# model_3000.pt).
#   v1  from microdock-v2's scoot_undock (training/scoot_undock_1100.pt), 1500 iterations: the hood, the magnet up to
#       2-8 N. microduck-undock version 1 is its model_2300.pt.
#   s2  from version 1 (training/v1_2300.pt), 701 iterations: the magnet up to 2-16 N, the runtime's current limit in
#       half the episodes. It ends at model_3000.pt.
#   s3  from s2's model_3000.pt (training/s2_3000.pt), 1000 iterations: 80 % of the docked starts with the tip fully
#       seated, a 4-16 N magnet, the action-rate cost doubled. microduck-undock version 2 is its model_3999.pt.
#   export CHECKPOINT ONNX: the ONNX for the robot, with the observation normalizer baked in.
# Run a smoke test first: ENVS=64 ITERS=5 START=... train_stages.sh STAGE.
set -euo pipefail
STAGE=${1:?v1, s2, s3 or export}
export WANDB_MODE=${WANDB_MODE:-disabled}
export MICRODUCK_BW_HIP_LIMIT=3 MICRODUCK_BW_SEAT_MU=0.25,0.7 MICRODUCK_BW_HEAD_TERM=1.2 MICRODUCK_BW_CURRICULUM_CAP=1499
export MICRODUCK_BW_YAW_L1=1.0 MICRODUCK_UH_ROBOTD=1 MICRODUCK_UH_PROB=0.6 MICRODUCK_UH_D50=0.3,1.0 MICRODUCK_UH_VX=0.04,0.08
case $STAGE in
  v1) IT=1100; N=1500; export MICRODUCK_UH_F="0:2-4,1300:2-5,1500:2-6.5,1700:2-8";;
  s2) IT=2300; N=701; export MICRODUCK_UH_F="0:2-8,2450:2-10,2600:2-12,2800:2-14,3000:2-16" MICRODUCK_UH_CAP=1.0 \
        MICRODUCK_UH_CAP_PROB=0.5;;
  s3) IT=3000; N=1000; export MICRODUCK_UH_F="0:4-12,3150:4-14,3300:4-16" MICRODUCK_UH_CAP=1.0 MICRODUCK_UH_CAP_PROB=0.5 \
        MICRODUCK_UH_SEATED_PROB=0.8 MICRODUCK_UH_RATE_SCALE=2.0;;
  export) exec uv run scripts/export.py Mjlab-UndockHood-Flat-MicroDuck --checkpoint-file "${2:?CHECKPOINT}" \
            --onnx-file "${3:?ONNX}";;
  *) echo "STAGE: v1, s2, s3 or export"; exit 1;;
esac
START=${START:?the checkpoint to start from (.pt)}; ENVS=${ENVS:-4096}
EXP=logs/rsl_rl/microduck_undock_hood; mkdir -p $EXP/start_$STAGE && cp "$START" $EXP/start_$STAGE/model_$IT.pt
uv run train Mjlab-UndockHood-Flat-MicroDuck --env.scene.num-envs $ENVS --agent.max-iterations ${ITERS:-$N} \
  --agent.resume True --agent.load-run start_$STAGE --agent.load-checkpoint model_$IT.pt --agent.run-name $STAGE
