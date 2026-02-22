#!/bin/bash

# ==========================================================
# Slurm 設定 (sbatch オプション)
# ==========================================================
#SBATCH --job-name=cosmos_pipeline
#SBATCH --partition=part-group_25b505
#SBATCH --nodelist=aic-gh2b-310061
#SBATCH --gpus=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# ログ用ディレクトリの作成
mkdir -p logs

# ==========================================================
# 環境セットアップ
# ==========================================================
# 1. ディレクトリ移動
cd /home/group_25b505/group_5/sakai/dev/models/cosmos/cosmos-predict2.5

# 2. コンテナの起動と環境有効化
bash singularity/start_container.sh bash scripts/internal_task.sh