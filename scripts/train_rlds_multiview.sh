#!/bin/bash
# Multiview action-conditioned training with RLDS format data
# Trains on 2 camera views: observation.image.hand + observation.image.head

# ============================================================
# Environment variables
# ============================================================

# RLDS dataset path (required)
export RLDS_DATASET_PATH="${RLDS_DATASET_PATH:-datasets/}"

# Per-view text conditioning mode (choose one):
#   "hand_only" = only hand camera (view 0) gets text
#   "head_only" = only head camera (view 1) gets text
#   "both"      = both cameras get text
#   "none"      = neither camera gets text (default)
export RLDS_MULTIVIEW_TEXT_MODE="${RLDS_MULTIVIEW_TEXT_MODE:-none}"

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
WANDB_EXPERIMENT_NAME="${WANDB_EXPERIMENT_NAME:-2b_rlds_multiview_action_conditioned}"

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
# Launch training
# ============================================================

echo "=== RLDS Multiview Action-Conditioned Training ==="
echo "  RLDS_DATASET_PATH:           ${RLDS_DATASET_PATH}"
echo "  RLDS_MULTIVIEW_TEXT_MODE:     ${RLDS_MULTIVIEW_TEXT_MODE}"
echo "  IMAGINAIRE_OUTPUT_ROOT:      ${IMAGINAIRE_OUTPUT_ROOT}"
echo "  NPROC_PER_NODE:              ${NPROC_PER_NODE}"
echo "  MASTER_PORT:                 ${MASTER_PORT}"
echo "  CHECKPOINT_LOAD_PATH:        ${CHECKPOINT_LOAD_PATH:-<default>}"
echo "  WANDB_MODE:                  ${WANDB_MODE}"
echo "  WANDB_EXPERIMENT_NAME:       ${WANDB_EXPERIMENT_NAME}"
echo "  BATCH_SIZE:                  ${BATCH_SIZE}"
echo "  MAX_ITER:                    ${MAX_ITER}"
echo "  CHECKPOINT_SAVE_ITER:        ${CHECKPOINT_SAVE_ITER}"
echo "=================================================="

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
    -- experiment=ac_rlds_multiview_rectified_flow_2b \
    ~dataloader_train.dataloaders \
    ${EXTRA_OVERRIDES}
