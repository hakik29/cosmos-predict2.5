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

"""
World model adapter for bridging CEM optimization with Cosmos inference.

This module provides CosmosWorldModelAdapter that adapts Cosmos's Video2WorldInference
to the world model interface expected by CEM (Cross Entropy Method) optimization.
"""

import numpy as np
import torch
from loguru import logger

from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
from cem.mpc_utils import compute_new_pose


class CosmosWorldModelAdapter:
    """
    Adapts Cosmos Video2WorldInference to CEM's world model interface.

    The adapter bridges the gap between:
    - CEM's expected interface: world_model(context_frame, action_traj, context_pose)
    - Cosmos's interface: generate_vid2world(prompt, input_path, action, ...)

    Key responsibilities:
    1. Format conversion between CEM's [B, T, HW, D] and Cosmos's [B, C, T, H, W]
    2. Pixel value normalization between [-1, 1] and [0, 255] uint8
    3. Batched inference over multiple CEM samples (processed serially)
    4. Pose computation using action integration
    """

    def __init__(
        self,
        cosmos_inference: Video2WorldInference,
        resolution: tuple[int, int],
        guidance: float,
        num_steps: int,
        prompt: str,
        negative_prompt: str,
        action_scaler: float = 20.0,
        gripper_scale: float = 1.0,
    ):
        """
        Initialize the world model adapter.

        Args:
            cosmos_inference: Initialized Video2WorldInference instance
            resolution: (H, W) tuple for video resolution
            guidance: Classifier-free guidance scale
            num_steps: Number of diffusion sampling steps
            prompt: Text prompt for generation
            negative_prompt: Negative prompt for CFG
            action_scaler: Scale factor for xyz and rotation actions (default: 20.0)
            gripper_scale: Scale factor for gripper action (default: 1.0)
        """
        self.cosmos = cosmos_inference
        self.resolution = resolution
        self.guidance = guidance
        self.num_steps = num_steps
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.action_scaler = action_scaler
        self.gripper_scale = gripper_scale

    def __call__(
        self,
        context_frame: torch.Tensor,
        action_traj: torch.Tensor,
        context_pose: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        World model forward pass for CEM optimization.

        This method processes a batch of action trajectories and predicts the
        resulting frames and poses using Cosmos as the world model.

        Cosmos generates multiple frames at once (rollout horizon) from:
        - Initial frame + action sequence [rollout, 7] → [rollout+1] frames

        Args:
            context_frame: Initial observation [B, 1, HW, D=3] in range [-1, 1]
            action_traj: Action sequences [B, rollout, 7]
            context_pose: Initial poses [B, 1, 7]

        Returns:
            final_frame: Final predicted frames [B, 1, HW, D=3] in range [-1, 1]
            final_pose: Final predicted poses [B, 1, 7]

        Note:
            Due to Cosmos's API design, samples are processed serially.
            For B=100 samples, this means 100 sequential forward passes.
            Each forward pass generates the entire rollout at once.
        """
        B, rollout, _ = action_traj.shape
        H, W = self.resolution

        final_frames = []
        final_poses = []

        # Process each sample serially (Cosmos limitation)
        for b in range(B):
            # 1. Convert context_frame from CEM format to Cosmos format
            # CEM: [1, HW, 3] in [-1, 1] -> Cosmos: [1, 3, 1, H, W] uint8 [0, 255]
            frame = context_frame[b].reshape(1, H, W, 3).permute(0, 3, 1, 2)  # [1, 3, H, W]
            frame = ((frame + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
            frame = frame.unsqueeze(2)  # [1, 3, 1, H, W]

            # 2. Prepare video input: initial frame + rollout zero frames
            # Cosmos generates rollout+1 frames total
            num_frames = rollout + 1
            vid_input = torch.cat(
                [frame, torch.zeros_like(frame).repeat(1, 1, rollout, 1, 1)],
                dim=2,
            )  # [1, 3, rollout+1, H, W]

            # 3. Scale actions for Cosmos (consistent with action_conditioned training)
            scaled_actions = action_traj[b].clone()  # [rollout, 7]
            scaled_actions[:, :6] *= self.action_scaler  # xyz (3) + rotation (3)
            scaled_actions[:, 6] *= self.gripper_scale  # gripper (1)

            # 4. Run Cosmos inference to predict entire rollout
            try:
                video = self.cosmos.generate_vid2world(
                    prompt=self.prompt,
                    input_path=vid_input,
                    action=scaled_actions,  # [rollout, 7]
                    guidance=self.guidance,
                    num_video_frames=num_frames,
                    num_latent_conditional_frames=1,
                    resolution=f"{H},{W}",
                    seed=np.random.randint(0, 1000000),
                    num_steps=self.num_steps,
                    negative_prompt=self.negative_prompt,
                )  # [1, 3, rollout+1, H, W] in [-1, 1]
            except Exception as e:
                logger.error(f"Cosmos inference failed for sample {b}: {e}")
                # Return zero frame and unchanged pose on failure
                final_frame = torch.zeros_like(context_frame[b:b+1])
                final_pose = context_pose[b:b+1]
                final_frames.append(final_frame)
                final_poses.append(final_pose)
                continue

            # 5. Extract final frame (last frame) and convert back to CEM format
            # Cosmos: [1, 3, 1, H, W] in [-1, 1] -> CEM: [1, HW, 3] in [-1, 1]
            final_frame = video[:, :, -1:, :, :]  # [1, 3, 1, H, W]
            final_frame = final_frame.squeeze(2).permute(0, 2, 3, 1)  # [1, H, W, 3]
            final_frame = final_frame.reshape(1, H * W, 3)  # [1, HW, 3]
            final_frames.append(final_frame)

            # 6. Compute final pose by integrating all actions
            # Since Cosmos doesn't return pose, we integrate the action sequence
            current_pose = context_pose[b:b+1]  # [1, 1, 7]

            for t in range(rollout):
                action = action_traj[b, t:t+1].unsqueeze(0)  # [1, 1, 7]
                try:
                    current_pose = compute_new_pose(current_pose, action)  # [1, 1, 7]
                except Exception as e:
                    logger.warning(f"Pose computation failed for sample {b}, step {t}: {e}")
                    # Fallback: simple additive update
                    current_pose = current_pose.clone()
                    current_pose[0, 0, :3] += action[0, 0, :3]  # xyz delta
                    current_pose[0, 0, -1] = torch.clamp(
                        current_pose[0, 0, -1] + action[0, 0, -1],
                        0, 1
                    )  # gripper

            final_poses.append(current_pose)

        # Stack results
        final_frames = torch.stack([f.squeeze(0) for f in final_frames], dim=0)  # [B, HW, 3]
        final_frames = final_frames.unsqueeze(1)  # [B, 1, HW, 3]
        final_poses = torch.cat(final_poses, dim=0)  # [B, 1, 7]

        return final_frames, final_poses

    def generate_video_from_actions(
        self,
        initial_frame: torch.Tensor,
        actions: torch.Tensor,
        seed: int = 0,
    ) -> torch.Tensor:
        """
        Generate a complete video rollout from initial frame and action sequence.

        This is a utility method for visualization and result saving, not used
        during CEM optimization.

        Args:
            initial_frame: Initial frame [1, 3, 1, H, W] uint8 [0, 255]
            actions: Action sequence [T, 7] (unscaled)
            seed: Random seed for reproducibility

        Returns:
            Generated video [1, 3, T+1, H, W] in [-1, 1]
        """
        H, W = self.resolution
        T = actions.shape[0]
        num_frames = T + 1

        # Scale actions for Cosmos (consistent with action_conditioned training)
        scaled_actions = actions.clone()
        scaled_actions[:, :6] *= self.action_scaler  # xyz (3) + rotation (3)
        scaled_actions[:, 6] *= self.gripper_scale  # gripper (1)

        # Prepare video input
        vid_input = torch.cat(
            [initial_frame, torch.zeros_like(initial_frame).repeat(1, 1, T, 1, 1)],
            dim=2,
        )  # [1, 3, T+1, H, W]

        # Generate video
        video = self.cosmos.generate_vid2world(
            prompt=self.prompt,
            input_path=vid_input,
            action=scaled_actions,
            guidance=self.guidance,
            num_video_frames=num_frames,
            num_latent_conditional_frames=1,
            resolution=f"{H},{W}",
            seed=seed,
            num_steps=self.num_steps,
            negative_prompt=self.negative_prompt,
        )

        return video
