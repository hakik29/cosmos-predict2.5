# 仮想環境の有効化とHugging Faceログイン
source .venv/bin/activate
HF_TOKEN=""
hf auth login --token {$HF_TOKEN}

# ==========================================================
# 環境変数とパスの設定
# ==========================================================
export RLDS_DATASET_PATH=/root/workspace/cosmos/datasets/task48
export RLDS_CAMERA_KEY=observation.image.head
export IMAGINAIRE_OUTPUT_ROOT=/root/workspace/cosmos/head_checkpoints_50k
export NPROC_PER_NODE=8
export BATCH_SIZE=32
export MAX_ITER=50000
export CHECKPOINT_SAVE_ITER=5000
export WANDB_EXPERIMENT_NAME=image_head_50k

# チェックポイントディレクトリの定義
CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/image_head_50k/checkpoints

# ==========================================================
# 実行フェーズ
# ==========================================================

echo "--- Phase 1: Training ---"
bash scripts/train_rlds.sh

echo "--- Phase 2: Converting Checkpoint ---"
if [ -f "$CHECKPOINTS_DIR/latest_checkpoint.txt" ]; then
    CHECKPOINT_ITER=$(cat $CHECKPOINTS_DIR/latest_checkpoint.txt)
    LATEST_CHECKPOINT_PATH=$CHECKPOINTS_DIR/$CHECKPOINT_ITER
    
    python ./scripts/convert_distcp_to_pt.py \
        $LATEST_CHECKPOINT_PATH/model \
        $LATEST_CHECKPOINT_PATH
else
    echo "Error: latest_checkpoint.txt not found."
    exit 1
fi

echo "--- Phase 3: Inference ---"
python examples/action_conditioned.py \
    -i assets/action_conditioned/rlds/inference_params.json \
    -o outputs/action_conditioned/hsr/image_head_50k \
    --experiment ac_rlds_rectified_flow_2b \
    --checkpoint-path $LATEST_CHECKPOINT_PATH/model_ema_bf16.pt \
    --evaluate True

echo "Pipeline completed."