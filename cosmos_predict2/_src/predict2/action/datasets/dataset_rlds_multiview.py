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
Multiview RLDS (LeRobot format) Dataset for action-conditioned video prediction.

Loads multiple camera views (e.g., observation.image.hand, observation.image.head)
and concatenates them temporally for multiview training.

Run this command to interactively debug:
PYTHONPATH=. python cosmos_predict2/_src/predict2/action/datasets/dataset_rlds_multiview.py
"""

import time
import traceback
import warnings
from typing import Dict, List, Optional

import numpy as np
import torch

from cosmos_predict2._src.predict2.action.datasets.dataset_rlds import Dataset_RLDS


class Dataset_RLDS_MultiView(Dataset_RLDS):
    """Dataset class for loading multiview RLDS format (LeRobot) robot action-conditional data.

    Extends Dataset_RLDS to load multiple camera views simultaneously.
    Frames from different views are concatenated temporally: (C, V*T, H, W).
    """

    def __init__(
        self,
        camera_keys: Optional[List[str]] = None,
        text_conditioned_views: Optional[List[int]] = None,
        **kwargs,
    ):
        """Initialize the multiview RLDS dataset.

        Args:
            camera_keys: List of camera keys to load (e.g., ["observation.image.hand", "observation.image.head"]).
                Defaults to ["observation.image.hand", "observation.image.head"].
            text_conditioned_views: List of view indices that receive text conditioning.
                Views not in this list will have zero text embeddings.
                Defaults to [0] (only the first camera gets text).
            **kwargs: All other arguments passed to Dataset_RLDS.
        """
        if camera_keys is None:
            camera_keys = ["observation.image.hand", "observation.image.head"]
        self.camera_keys = camera_keys
        self.n_views = len(camera_keys)

        if text_conditioned_views is None:
            text_conditioned_views = [0]
        self.text_conditioned_views = text_conditioned_views

        # Initialize base class with the first camera key
        # (base class uses self.camera_key for single-view loading)
        kwargs["camera_key"] = camera_keys[0]
        super().__init__(**kwargs)

        # Verify all camera video files exist for each sample
        self._verify_multiview_samples()

    def _verify_multiview_samples(self):
        """Verify that all camera views exist for each sample."""
        valid_samples = []
        for sample in self.samples:
            episode_index = sample["episode_index"]
            all_exist = True
            for cam_key in self.camera_keys:
                video_path = self.metadata.get_video_path(episode_index, cam_key)
                import os
                if not os.path.exists(video_path):
                    all_exist = False
                    break
            if all_exist:
                valid_samples.append(sample)

        if len(valid_samples) < len(self.samples):
            print(
                f"[Dataset_RLDS_MultiView] Filtered {len(self.samples)} -> {len(valid_samples)} "
                f"samples (missing multiview video files skipped)"
            )
        self.samples = valid_samples
        print(f"[Dataset_RLDS_MultiView] {len(self.samples)} multiview samples for {self.mode}")

    def __str__(self):
        return (
            f"Dataset_RLDS_MultiView: {len(self.samples)} samples from {self.dataset_path}, "
            f"cameras={self.camera_keys}"
        )

    def __getitem__(self, index: int) -> Dict:
        """Get a multiview sample from the dataset.

        Args:
            index: Sample index

        Returns:
            Dictionary with:
                - video: [C, V*T, H, W] uint8 tensor (views concatenated temporally)
                - action: [T-1, action_dim] float32 tensor (scaled)
                - view_indices: [V*T] int64 tensor (which view each frame belongs to)
                - sample_n_views: int tensor (number of views)
                - front_cam_view_idx_sample_position: int tensor (position of main camera)
                - num_video_frames_per_view: int tensor (frames per view)
                - t5_text_embeddings: [V*512, 1024] bfloat16 tensor
                - t5_text_mask: [V*512] int64 tensor
                - ai_caption: [[task_description]] (list of list, single caption mode)
                - fps: Frames per second
                - image_size: [4] tensor
                - num_frames: Number of total frames (V*T)
                - padding_mask: [1, 256, 256] tensor
                - __key__: Unique sample identifier
        """
        if self.mode != "train":
            np.random.seed(index)
            import random
            random.seed(index)

        try:
            sample = self.samples[index]
            episode_index = sample["episode_index"]
            frame_ids = sample["frame_ids"]

            # Load episode data (for actions)
            episode_data = self._load_episode_data(episode_index)

            data = {}

            # Load video frames from all cameras
            all_view_frames = []
            for cam_key in self.camera_keys:
                video_path = self.metadata.get_video_path(episode_index, cam_key)
                frames = self._load_video(video_path, frame_ids)
                frames = frames.astype(np.uint8)
                frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # [T, C, H, W]

                if self.normalize:
                    frames = self.preprocess(frames)
                else:
                    frames = self.not_norm_preprocess(frames)
                    frames = torch.clamp(frames * 255.0, 0, 255).to(torch.uint8)

                # Rearrange to [C, T, H, W]
                video = frames.permute(1, 0, 2, 3)
                all_view_frames.append(video.to(dtype=torch.uint8))

            # Concatenate views temporally: [C, V*T, H, W]
            T = all_view_frames[0].shape[1]
            data["video"] = torch.cat(all_view_frames, dim=1)  # [C, V*T, H, W]

            # Load actions (shared across views)
            if self.load_action:
                actions = self._extract_actions(episode_data, frame_ids)
                actions = actions * self.c_act_scaler
                data["action"] = actions.float()

            # Multiview metadata
            # view_indices: [V*T] - which view each frame belongs to
            view_indices = torch.cat([
                torch.full((T,), view_idx, dtype=torch.int64)
                for view_idx in range(self.n_views)
            ])
            data["view_indices"] = view_indices.cuda()

            data["sample_n_views"] = torch.tensor(self.n_views, dtype=torch.int64).cuda()
            data["front_cam_view_idx_sample_position"] = torch.tensor(0, dtype=torch.int64).cuda()
            data["num_video_frames_per_view"] = torch.tensor(T, dtype=torch.int64).cuda()

            # Metadata
            parquet_path = self.metadata.get_data_path(episode_index)
            data["annotation_file"] = parquet_path
            data["__key__"] = f"episode_{episode_index:06d}_frame_{frame_ids[0]:06d}"

            # T5 embeddings: [V*512, 1024]
            # For multiview, text embeddings are V*512 tokens (512 per view)
            data["t5_text_embeddings"] = torch.zeros(
                self.n_views * 512, 1024, dtype=torch.bfloat16
            ).cuda()

            data["t5_text_mask"] = torch.ones(
                self.n_views * 512, dtype=torch.int64
            ).cuda()

            # Caption as list of list for multiview.
            # Use multiple-caption mode: one caption per view.
            # Views in text_conditioned_views get the real task description;
            # other views get " " (empty string → empty text embedding).
            task_description = self._get_task_description(episode_index)
            per_view_captions = []
            for view_idx in range(self.n_views):
                if view_idx in self.text_conditioned_views:
                    per_view_captions.append(task_description)
                else:
                    per_view_captions.append(" ")
            data["ai_caption"] = [per_view_captions]

            data["fps"] = 4
            data["image_size"] = 256 * torch.ones(4).cuda()
            data["num_frames"] = self.n_views * T
            data["padding_mask"] = torch.zeros(1, 256, 256).cuda()

            # ref_cam_view_idx_sample_position for multiview conditioner
            data["ref_cam_view_idx_sample_position"] = torch.tensor(0, dtype=torch.int64).cuda()

            return data

        except Exception:
            warnings.warn(
                f"Invalid data encountered: episode {self.samples[index]['episode_index']}. "
                f"Skipped (by randomly sampling another sample)."
            )
            warnings.warn("FULL TRACEBACK:")
            warnings.warn(traceback.format_exc())
            self.wrong_number += 1
            print(f"Wrong samples: {self.wrong_number}")
            return self[np.random.randint(len(self.samples))]


if __name__ == "__main__":
    """
    Run this command to interactively debug:
    PYTHONPATH=. python cosmos_predict2/_src/predict2/action/datasets/dataset_rlds_multiview.py
    """

    # Test with the RLDS dataset
    dataset_path = "datasets/"

    dataset = Dataset_RLDS_MultiView(
        dataset_path=dataset_path,
        video_size=[480, 640],
        fps_downsample_ratio=1,
        num_action_per_chunk=12,
        camera_keys=["observation.image.hand", "observation.image.head"],
        text_conditioned_views=[0],
        action_key="action.relative",
        action_dim=11,
        mode="train",
        debug=True,
    )

    print(f"Dataset: {dataset}")
    print(f"Number of samples: {len(dataset)}")

    # Test loading a few samples
    indices = [0, 1, 2]
    for idx in indices:
        start_time = time.time()
        sample = dataset[idx]
        end_time = time.time()

        print(f"\n--- Sample {idx} ---")
        print(f"  video shape: {sample['video'].shape}")
        print(f"  video dtype: {sample['video'].dtype}")
        print(f"  action shape: {sample['action'].shape}")
        print(f"  action dtype: {sample['action'].dtype}")
        print(f"  view_indices shape: {sample['view_indices'].shape}")
        print(f"  view_indices: {sample['view_indices']}")
        print(f"  sample_n_views: {sample['sample_n_views']}")
        print(f"  num_video_frames_per_view: {sample['num_video_frames_per_view']}")
        print(f"  t5_text_embeddings shape: {sample['t5_text_embeddings'].shape}")
        print(f"  ai_caption: {sample['ai_caption']}")
        print(f"  __key__: {sample['__key__']}")
        print(f"  Time: {end_time - start_time:.3f}s")

    print("\n--- Interactive debugging ---")
    from IPython import embed
    embed()
