# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CEM-based action optimization using Cosmos world model.

This script optimizes action sequences to achieve a goal state from an initial state
using Cross Entropy Method (CEM) with Cosmos as the world model.

Example usage:
    python cem/cem_optimization.py \\
        --data-file assets/data.npz \\
        --output-dir outputs/cem_test \\
        --cem-steps 50 \\
        --cem-samples 20 \\
        --rollout 5

The NPZ file should contain:
    - initial_image: Initial image as numpy array (H, W, 3) uint8
    - goal_image: Goal image as numpy array (H, W, 3) uint8
    - initial_state: Initial state as numpy array (7,) [x, y, z, roll, pitch, yaw, gripper]
"""

import json
from pathlib import Path

import mediapy
import numpy as np
import pydantic
import torch
import torchvision
import tyro
from loguru import logger
from PIL import Image

from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir
from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
from cosmos_predict2.config import MODEL_CHECKPOINTS, handle_tyro_exception, is_rank0
from cem.cem_optimization_config import (
    CEMOptimizationArguments,
    CEMSetupArguments,
)
from cem.cem_world_model_adapter import CosmosWorldModelAdapter
from cem.mpc_utils import cem


class Args(pydantic.BaseModel):
    """Command-line arguments."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    setup: CEMSetupArguments
    """Setup arguments for model initialization."""
    cem: CEMOptimizationArguments
    """CEM optimization parameters."""


def load_data_from_npz(
    data_file: Path,
    resolution: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Load initial image, goal image, and initial state from NPZ file.

    Args:
        data_file: Path to NPZ file containing initial_image, goal_image, and initial_state
        resolution: (H, W) target resolution

    Returns:
        Tuple of (initial_img, goal_img, initial_pose):
            - initial_img: Initial image tensor [1, 3, 1, H, W] uint8 [0, 255]
            - goal_img: Goal image tensor [1, 3, 1, H, W] uint8 [0, 255]
            - initial_pose: Initial pose tensor [1, 1, 7]
    """
    H, W = resolution

    # Load NPZ file
    data = np.load(data_file)

    # Verify required keys
    required_keys = ["initial_image", "goal_image", "initial_state"]
    for key in required_keys:
        if key not in data:
            raise ValueError(f"NPZ file must contain '{key}' field. Found keys: {list(data.keys())}")

    # Load and prepare initial image
    initial_img_array = data["initial_image"]
    if initial_img_array.shape != (H, W, 3) and len(initial_img_array.shape) == 3:
        # Resize if dimensions don't match
        initial_img_array = mediapy.resize_image(initial_img_array, (H, W))
    initial_img = torch.from_numpy(initial_img_array).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    initial_img = initial_img.to(torch.uint8)

    # Load and prepare goal image
    goal_img_array = data["goal_image"]
    if goal_img_array.shape != (H, W, 3) and len(goal_img_array.shape) == 3:
        # Resize if dimensions don't match
        goal_img_array = mediapy.resize_image(goal_img_array, (H, W))
    goal_img = torch.from_numpy(goal_img_array).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    goal_img = goal_img.to(torch.uint8)

    # Load initial state
    initial_state = data["initial_state"]
    if len(initial_state.shape) == 0:
        initial_state = initial_state.reshape(-1)
    if initial_state.shape[0] != 7:
        raise ValueError(f"initial_state must have 7 dimensions, got {initial_state.shape[0]}")
    initial_pose = torch.tensor(initial_state, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    return initial_img, goal_img, initial_pose


def prepare_cem_frame(
    image_tensor: torch.Tensor,
    resolution: tuple[int, int],
) -> torch.Tensor:
    """
    Convert image tensor to CEM frame format.

    Args:
        image_tensor: Image [1, 3, 1, H, W] uint8 [0, 255]
        resolution: (H, W) resolution

    Returns:
        CEM frame [1, 1, HW, 3] in range [-1, 1]
    """
    H, W = resolution

    # Convert uint8 [0, 255] to float [-1, 1]
    frame = image_tensor.squeeze(2).float() / 255.0  # [1, 3, H, W] in [0, 1]
    frame = frame * 2 - 1  # [1, 3, H, W] in [-1, 1]

    # Reshape to CEM format [1, H, W, 3] -> [1, HW, 3]
    frame = frame.permute(0, 2, 3, 1)  # [1, H, W, 3]
    frame = frame.reshape(1, H * W, 3)  # [1, HW, 3]
    frame = frame.unsqueeze(1)  # [1, 1, HW, 3]

    return frame


def get_objective_function(objective_name: str):
    """
    Get objective function for CEM optimization.

    Args:
        objective_name: Name of objective function ('l1' or 'l2')

    Returns:
        Objective function that computes distance between states
    """
    if objective_name == "l1":
        return lambda a, b: torch.mean(torch.abs(a - b), dim=-1)
    elif objective_name == "l2":
        return lambda a, b: torch.mean((a - b) ** 2, dim=-1)
    else:
        raise ValueError(f"Unknown objective function: {objective_name}")


def save_optimization_results(
    optimal_actions: torch.Tensor,
    initial_img: torch.Tensor,
    world_model: CosmosWorldModelAdapter,
    args: CEMOptimizationArguments,
):
    """
    Save optimized actions and generated video.

    Args:
        optimal_actions: Optimized action sequence [1, rollout, 7]
        initial_img: Initial frame [1, 3, 1, H, W] uint8
        world_model: World model adapter for video generation
        args: CEM optimization arguments
    """
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save actions as numpy array
    if args.save_actions:
        actions_np = optimal_actions[0].cpu().numpy()  # [rollout, 7]
        actions_path = args.output_dir / "optimized_actions.npy"
        np.save(actions_path, actions_np)
        logger.info(f"Saved optimized actions to {actions_path}")
        logger.info(f"Action shape: {actions_np.shape}")

    # 2. Generate and save video using optimized actions
    if args.save_video:
        logger.info("Generating video with optimized actions...")

        try:
            video = world_model.generate_video_from_actions(
                initial_frame=initial_img,
                actions=optimal_actions[0],  # [rollout, 7]
                seed=args.seed,
            )  # [1, 3, T+1, H, W] in [-1, 1]

            # Convert to [0, 255] uint8 and save
            video_normalized = (video + 1) / 2  # [-1, 1] -> [0, 1]
            video_uint8 = (torch.clamp(video_normalized[0], 0, 1) * 255).to(torch.uint8)
            video_np = video_uint8.permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, C]

            video_path = args.output_dir / "optimized_trajectory.mp4"
            mediapy.write_video(str(video_path), video_np, fps=args.save_fps)
            logger.info(f"Saved video to {video_path}")

        except Exception as e:
            logger.error(f"Failed to generate video: {e}")

    # 3. Save metadata
    metadata = {
        "cem_steps": args.cem_steps,
        "cem_samples": args.cem_samples,
        "cem_topk": args.cem_topk,
        "rollout": args.rollout,
        "maxnorm": args.maxnorm,
        "guidance": args.guidance,
        "resolution": args.resolution,
        "objective": args.objective,
        "num_steps": args.num_steps,
        "seed": args.seed,
        "action_scaler": args.action_scaler,
        "gripper_scale": args.gripper_scale,
    }
    metadata_path = args.output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {metadata_path}")


def run_cem_optimization(
    setup_args: CEMSetupArguments,
    cem_args: CEMOptimizationArguments,
):
    """
    Run CEM-based action optimization using Cosmos world model.

    Args:
        setup_args: Setup arguments for model initialization
        cem_args: CEM optimization parameters
    """
    torch.enable_grad(False)  # Disable gradients for inference

    # 1. Initialize Cosmos world model
    logger.info("Initializing Cosmos world model...")
    checkpoint = MODEL_CHECKPOINTS[setup_args.model_key]
    experiment = setup_args.experiment or checkpoint.experiment
    checkpoint_path = setup_args.checkpoint_path or checkpoint.s3.uri

    if experiment is None:
        raise ValueError("Experiment name must be provided")

    video2world = Video2WorldInference(
        experiment_name=experiment,
        ckpt_path=checkpoint_path,
        s3_credential_path="",
        context_parallel_size=setup_args.context_parallel_size,
        config_file=setup_args.config_file,
    )

    mem_bytes = torch.cuda.memory_allocated(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"GPU memory usage after model load: {mem_bytes / (1024**3):.2f} GB")

    # 2. Create world model adapter
    H, W = map(int, cem_args.resolution.split(","))
    world_model = CosmosWorldModelAdapter(
        cosmos_inference=video2world,
        resolution=(H, W),
        guidance=cem_args.guidance,
        num_steps=cem_args.num_steps,
        prompt=cem_args.prompt,
        negative_prompt=cem_args.negative_prompt,
        action_scaler=cem_args.action_scaler,
        gripper_scale=cem_args.gripper_scale,
    )
    logger.info(f"Created world model adapter with resolution {H}x{W}")
    logger.info(f"Action scaler: {cem_args.action_scaler}, Gripper scale: {cem_args.gripper_scale}")

    # 3. Load images and initial state from NPZ file
    logger.info(f"Loading data from {cem_args.data_file}")
    initial_img, goal_img, initial_pose = load_data_from_npz(cem_args.data_file, (H, W))

    # 4. Convert to CEM format
    context_frame = prepare_cem_frame(initial_img, (H, W))  # [1, 1, HW, 3]
    goal_frame = prepare_cem_frame(goal_img, (H, W))  # [1, 1, HW, 3]

    logger.info(f"Initial pose: {initial_pose[0, 0].tolist()}")
    logger.info(f"Context frame shape: {context_frame.shape}")
    logger.info(f"Goal frame shape: {goal_frame.shape}")

    # 5. Run CEM optimization
    logger.info("=" * 80)
    logger.info("Starting CEM optimization")
    logger.info(f"  CEM steps: {cem_args.cem_steps}")
    logger.info(f"  Samples per iteration: {cem_args.cem_samples}")
    logger.info(f"  Elite samples (topk): {cem_args.cem_topk}")
    logger.info(f"  Rollout horizon: {cem_args.rollout}")
    logger.info(f"  Max action norm: {cem_args.maxnorm}")
    logger.info(f"  Objective: {cem_args.objective}")
    logger.info("=" * 80)

    try:
        optimal_actions = cem(
            context_frame=context_frame,
            context_pose=initial_pose,
            goal_frame=goal_frame,
            world_model=world_model,
            rollout=cem_args.rollout,
            cem_steps=cem_args.cem_steps,
            samples=cem_args.cem_samples,
            topk=cem_args.cem_topk,
            maxnorm=cem_args.maxnorm,
            momentum_mean=cem_args.momentum_mean,
            momentum_std=cem_args.momentum_std,
            momentum_mean_gripper=cem_args.momentum_mean_gripper,
            momentum_std_gripper=cem_args.momentum_std_gripper,
            objective=get_objective_function(cem_args.objective),
            verbose=cem_args.verbose,
        )  # Returns [1, rollout, 7]

        logger.info("CEM optimization completed successfully")
        logger.info(f"Optimal actions shape: {optimal_actions.shape}")

    except Exception as e:
        logger.error(f"CEM optimization failed: {e}")
        raise

    # 6. Save results
    logger.info("Saving optimization results...")
    save_optimization_results(
        optimal_actions=optimal_actions,
        initial_img=initial_img,
        world_model=world_model,
        args=cem_args,
    )

    logger.info("=" * 80)
    logger.info("Optimization complete!")
    logger.info(f"Results saved to {cem_args.output_dir}")
    logger.info("=" * 80)

    # 7. Cleanup
    video2world.cleanup()


def main(args: Args) -> None:
    """Main entry point."""
    init_output_dir(args.setup.output_dir, profile=False)
    run_cem_optimization(args.setup, args.cem)


if __name__ == "__main__":
    init_environment()

    try:
        args = tyro.cli(
            Args,
            description=__doc__,
            console_outputs=is_rank0(),
            config=(tyro.conf.OmitArgPrefixes,),
        )
    except Exception as e:
        handle_tyro_exception(e)

    main(args)

    cleanup_environment()
