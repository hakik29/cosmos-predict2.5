#!/bin/bash
# Action-conditioned training with RLDS format data
# Supports optional text conditioning from episodes.jsonl "tasks" field.

# ============================================================
# Environment variables
# ============================================================

# RLDS dataset path (required)
export RLDS_DATASET_PATH="${RLDS_DATASET_PATH:-datasets/}"

# RLDS camera key (default: observation.image.hand)
export RLDS_CAMERA_KEY="${RLDS_CAMERA_KEY:-observation.image.hand}"

# Checkpoint output directory (default: /tmp/imaginaire4-output)
export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-/tmp/imaginaire4-output}"

# W&B API key (set to enable wandb logging)
export WANDB_API_KEY=wandb_v1_7gb6Zmv0qfWZtoqzwrwxMNRxyPI

# ============================================================
# Training parameters
# ============================================================

# Number of GPUs
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

# Master port for distributed training
MASTER_PORT="${MASTER_PORT:-12341}"

# Checkpoint to load (leave empty to use default)
CHECKPOINT_LOAD_PATH="${CHECKPOINT_LOAD_PATH:-}"

# W&B mode: "online" or "disabled"
# Note: Set to "online" after configuring a valid WANDB_API_KEY
WANDB_MODE="${WANDB_MODE:-online}"

# W&B experiment name (maps to job.name, shown as run name in wandb UI)
WANDB_EXPERIMENT_NAME="${WANDB_EXPERIMENT_NAME:-}"

# ============================================================
# Model architecture parameters
# ============================================================

# Number of latent conditional frames (0, 1, or 2; default: 1)
export NUM_LATENT_CONDITIONAL_FRAMES="${NUM_LATENT_CONDITIONAL_FRAMES:-1}"

# Number of actions per chunk, i.e., generated frames per step (default: 12)
export NUM_ACTION_PER_CHUNK="${NUM_ACTION_PER_CHUNK:-12}"

# ============================================================
# Text conditioning
# ============================================================
# Set ENABLE_TEXT_CONDITIONING=1 to enable text conditioning.
#
# Both modes use the same experiment (ac_rlds_rectified_flow_2b).
# The difference is the conditioner dropout rate, which is controlled
# by this env var (read at config import time by conditioner.py):
#
# When enabled (ENABLE_TEXT_CONDITIONING=1):
#   - dropout_rate=0.2: text embedding used 80% of the time
#   - Default W&B run name: 2b_rlds_text_action_conditioned
#
# When disabled (default, ENABLE_TEXT_CONDITIONING=0):
#   - dropout_rate=1.0: text always zeroed (no text conditioning)
#   - Default W&B run name: 2b_rlds_action_conditioned
export ENABLE_TEXT_CONDITIONING="${ENABLE_TEXT_CONDITIONING:-0}"

# ============================================================
# Configurable training settings
# ============================================================

# Batch size per GPU (default: 2)
BATCH_SIZE="${BATCH_SIZE:-2}"

# Maximum training iterations (default: 400000)
MAX_ITER="${MAX_ITER:-400000}"

# Checkpoint save interval (default: 2000)
CHECKPOINT_SAVE_ITER="${CHECKPOINT_SAVE_ITER:-2000}"

# ============================================================
# Resolve W&B name based on text conditioning flag
# (Both modes use the same experiment: ac_rlds_rectified_flow_2b)
# ============================================================

EXPERIMENT_NAME="ac_rlds_rectified_flow_2b"

if [ "${ENABLE_TEXT_CONDITIONING}" = "1" ]; then
    DEFAULT_WANDB_NAME="2b_rlds_text_action_conditioned"
else
    DEFAULT_WANDB_NAME="2b_rlds_action_conditioned"
fi

# Allow WANDB_EXPERIMENT_NAME to override the default
WANDB_EXPERIMENT_NAME="${WANDB_EXPERIMENT_NAME:-${DEFAULT_WANDB_NAME}}"

# ============================================================
# Launch training
# ============================================================

echo "=== RLDS Action-Conditioned Training ==="
echo "  RLDS_DATASET_PATH:        ${RLDS_DATASET_PATH}"
echo "  RLDS_CAMERA_KEY:          ${RLDS_CAMERA_KEY}"
echo "  IMAGINAIRE_OUTPUT_ROOT:   ${IMAGINAIRE_OUTPUT_ROOT}"
echo "  NPROC_PER_NODE:           ${NPROC_PER_NODE}"
echo "  MASTER_PORT:              ${MASTER_PORT}"
echo "  CHECKPOINT_LOAD_PATH:     ${CHECKPOINT_LOAD_PATH:-<default>}"
echo "  WANDB_MODE:               ${WANDB_MODE}"
echo "  WANDB_EXPERIMENT_NAME:    ${WANDB_EXPERIMENT_NAME}"
echo "  BATCH_SIZE:               ${BATCH_SIZE}"
echo "  MAX_ITER:                 ${MAX_ITER}"
echo "  CHECKPOINT_SAVE_ITER:     ${CHECKPOINT_SAVE_ITER}"
echo "  ENABLE_TEXT_CONDITIONING:         ${ENABLE_TEXT_CONDITIONING}"
echo "  EXPERIMENT_NAME:                  ${EXPERIMENT_NAME}"
echo "  NUM_LATENT_CONDITIONAL_FRAMES:    ${NUM_LATENT_CONDITIONAL_FRAMES}"
echo "  NUM_ACTION_PER_CHUNK:             ${NUM_ACTION_PER_CHUNK}"
echo "========================================="

# Build extra overrides
EXTRA_OVERRIDES="job.wandb_mode=${WANDB_MODE}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES} job.name=${WANDB_EXPERIMENT_NAME}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES} dataloader_train.batch_size=${BATCH_SIZE}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES} trainer.max_iter=${MAX_ITER}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES} checkpoint.save_iter=${CHECKPOINT_SAVE_ITER}"
if [ -n "${CHECKPOINT_LOAD_PATH}" ]; then
    EXTRA_OVERRIDES="${EXTRA_OVERRIDES} checkpoint.load_path=${CHECKPOINT_LOAD_PATH}"
fi

torchrun \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    -m scripts.train \
    --config=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py \
    -- experiment="${EXPERIMENT_NAME}" \
    ~dataloader_train.dataloaders \
    ${EXTRA_OVERRIDES}
