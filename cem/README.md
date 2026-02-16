# CEM Action Optimization with Cosmos World Model

このディレクトリには、CosmosをWorld Modelとして使用し、CEMでアクションを最適化するための実装が含まれています。

## 概要

初期画像とゴール画像が与えられた時に、CEM (Cross Entropy Method)を使ってロボットのアクションシーケンスを最適化します。Cosmosが予測モデル(World Model)として、各アクションシーケンスの結果を予測します。

## ファイル構成

```
cem/
├── cem_optimization.py          # メインCLIスクリプト
├── cem_optimization_config.py   # 設定用データクラス
├── cem_world_model_adapter.py   # CosmosとCEMを橋渡しするアダプター
├── mpc_utils.py                 # CEM実装とpose計算関数
├── __init__.py                  # パッケージ初期化
└── README.md                    # このファイル
```

## 使用方法

### 基本的な使用例

```bash
python cem/cem_optimization.py \
  --setup.output-dir outputs/cem_test \
  --setup.model robot_action_7B \
  --cem.data-file assets/data.npz \
  --cem.output-dir outputs/cem_test \
  --cem.cem-steps 50 \
  --cem.cem-samples 20 \
  --cem.rollout 5 \
  --cem.resolution "256,320"
```

### パラメータ調整例（高速テスト用）

計算時間を短縮するため、以下のパラメータで試すことをおすすめします：

```bash
python cem/cem_optimization.py \
  --setup.output-dir outputs/cem_quick_test \
  --setup.model robot_action_7B \
  --cem.data-file assets/data.npz \
  --cem.output-dir outputs/cem_quick_test \
  --cem.cem-steps 10 \
  --cem.cem-samples 10 \
  --cem.rollout 1 \
  --cem.resolution "192,256" \
  --cem.num-steps 20
```

## 入力ファイル形式

### NPZデータファイル

すべての入力データは1つのNPZファイルにまとめます：

```python
import numpy as np
from PIL import Image

# 画像を読み込む
initial_image = np.array(Image.open("initial.jpg"))  # (H, W, 3) uint8
goal_image = np.array(Image.open("goal.jpg"))        # (H, W, 3) uint8

# 初期状態 [x, y, z, roll, pitch, yaw, gripper]
initial_state = np.array([0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0])  # (7,)

# NPZファイルとして保存
np.savez(
    "data.npz",
    initial_image=initial_image,
    goal_image=goal_image,
    initial_state=initial_state
)
```

**NPZファイルの必須キー:**
- `initial_image`: 初期画像 numpy array (H, W, 3) uint8
- `goal_image`: ゴール画像 numpy array (H, W, 3) uint8
- `initial_state`: 初期状態 numpy array (7,) [x, y, z, roll, pitch, yaw, gripper]

**各要素の説明:**
- `x, y, z`: ロボットエンドエフェクタの位置 (メートル)
- `roll, pitch, yaw`: 回転角度 (ラジアン)
- `gripper`: グリッパーの開閉状態 (0.0=開, 1.0=閉)

## 出力

最適化が完了すると、以下のファイルが生成されます：

1. **optimized_actions.npy** - 最適化されたアクションシーケンス (shape: [rollout, 7])
2. **optimized_trajectory.mp4** - 最適化されたアクションで生成された動画
3. **metadata.json** - 最適化パラメータのメタデータ

## 主要パラメータ

### CEMパラメータ

- `--cem.cem-steps`: CEM最適化のイテレーション数 (デフォルト: 100)
- `--cem.cem-samples`: 各イテレーションでサンプルするアクション数 (デフォルト: 100)
- `--cem.cem-topk`: エリートサンプル数 (デフォルト: 10)
- `--cem.rollout`: プランニング時間軸 (デフォルト: 1)
- `--cem.maxnorm`: アクションの最大ノルム (デフォルト: 0.05)
- `--cem.momentum-mean`: 平均の更新モーメンタム (デフォルト: 0.25)
- `--cem.momentum-std`: 標準偏差の更新モーメンタム (デフォルト: 0.95)

### Cosmosパラメータ

- `--cem.guidance`: Classifier-free guidanceスケール (デフォルト: 7)
- `--cem.num-steps`: 拡散モデルのサンプリングステップ数 (デフォルト: 35)
- `--cem.resolution`: 動画解像度 "H,W" (デフォルト: "256,320")
- `--cem.action-scaler`: xyz/回転アクションのスケール係数 (デフォルト: 20.0)
- `--cem.gripper-scale`: グリッパーアクションのスケール係数 (デフォルト: 1.0)
- `--cem.prompt`: テキストプロンプト（オプション）

## パフォーマンスに関する注意

⚠️ **重要**: CEMは多数のCosmosの推論が必要です。

**計算量の見積もり:**
```
総推論回数 = cem_steps × cem_samples
例: 100ステップ × 100サンプル = 10,000回のCosmos推論
```

Cosmosは**複数ステップを一度に予測**します：
- 入力: 初期フレーム + rollout個のアクション
- 出力: rollout+1個のフレーム（一度の推論で生成）
- これにより、autoregressiveな1ステップ予測よりも効率的

### 高速化のための推奨設定:

1. **サンプル数を減らす**: `--cem.cem-samples 10-20`
2. **ステップ数を減らす**: `--cem.cem-steps 10-20`
3. **ロールアウトを短く**: `--cem.rollout 1`
4. **解像度を下げる**: `--cem.resolution "192,256"`
5. **拡散ステップを減らす**: `--cem.num-steps 20`

## トラブルシューティング

### GPU メモリ不足

以下のオプションを試してください：

```bash
--setup.offload-diffusion-model \
--setup.offload-tokenizer \
--setup.offload-text-encoder
```

### 最適化が収束しない

- `--cem.cem-steps` を増やす
- `--cem.cem-samples` を増やす
- `--cem.maxnorm` を調整する（大きくすると探索範囲が広がる）
- `--cem.momentum-mean` を小さくする（より適応的になる）

### 実行例が遅すぎる

最小限のテスト設定:

```bash
python cem/cem_optimization.py \
  --setup.output-dir outputs/test \
  --setup.model robot_action_7B \
  --cem.data-file test/data.npz \
  --cem.cem-steps 5 \
  --cem.cem-samples 5 \
  --cem.rollout 1
```

## アーキテクチャ

```
cem_optimization.py (CLI)
    ↓
CosmosWorldModelAdapter
    ↓
Video2WorldInference (Cosmos)
    ↓
CEM Optimization Loop
    ├── Action Sampling (全rollout一度に)
    ├── Cosmos Inference (World Model)
    │   └── rollout個のアクション → rollout+1個のフレーム
    ├── Objective Evaluation (最終フレームとゴールを比較)
    └── Distribution Update (エリートサンプルで更新)
```

### 主要コンポーネント

1. **CosmosWorldModelAdapter**: CEMのworld_modelインターフェースとCosmosのAPI間を変換
   - フォーマット変換: `[B, 1, HW, D]` + `[B, rollout, 7]` → Cosmos入力
   - Cosmos: `[B, C, T, H, W]` uint8 [0, 255]
   - ピクセル正規化: `[-1, 1]` ↔ `[0, 255] uint8`
   - Pose追跡: `compute_new_pose`でアクションを積分
   - **重要**: 一度のCosmos呼び出しでrollout全体を予測

2. **CEM最適化**: `mpc_utils.cem()`を使用
   - 全rolloutのアクションシーケンスを一度にサンプリング: `[samples, rollout, 7]`
   - World Modelで最終フレームを予測（rollout後の状態）
   - ゴールとの距離を計算（L1またはL2距離）
   - エリートサンプルで分布を更新

3. **アクションのスケーリング**: action_conditionedトレーニングと一致
   - xyz/回転: `action_scaler` (デフォルト: 20.0) で乗算
   - gripper: `gripper_scale` (デフォルト: 1.0) で乗算
   - Cosmosへの入力時にスケーリング、pose計算時は元のスケール

4. **座標系**: ローカル座標系でのアクション
   - xyz変化は現在の回転を基準としたローカル座標
   - `compute_new_pose`でローカル→グローバル変換を実行

## Cosmosの推論方式

### 重要な変更点

以前の実装では**1ステップずつautogressiveに予測**していましたが、現在は**Cosmos本来の方式**に従っています：

**変更前（誤った実装）:**
```python
for step in range(rollout):
    next_frame = world_model(current_frame, action[step])  # 1ステップずつ
    current_frame = next_frame
```

**変更後（正しい実装）:**
```python
# 一度に全rolloutを予測
final_frame = world_model(initial_frame, actions[:])  # rollout個のアクション
# Cosmosは rollout+1 個のフレームを生成し、最終フレームを返す
```

これは`action_conditioned.py`の推論方法と完全に一致しています：
```python
# action_conditioned.pyと同じ方式
vid_input = [initial_frame, zeros...zeros]  # [B, C, T, H, W]
video = cosmos.generate_vid2world(
    input_path=vid_input,
    action=actions,  # [T-1, 7]
    num_video_frames=T
)  # → [B, C, T, H, W]
```

## 参考

- `action_conditioned.py`: Cosmosのアクション条件付き推論の例
- `mpc_utils.py`: CEM実装とpose計算
- `cosmos_predict2/_src/predict2/inference/video2world.py`: Video2WorldInference API
