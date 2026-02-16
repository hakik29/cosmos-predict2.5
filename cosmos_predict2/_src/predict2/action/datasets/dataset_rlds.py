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
RLDS (LeRobot format) Dataset for action-conditioned video prediction.

Run this command to interactively debug:
PYTHONPATH=. python cosmos_predict2/_src/predict2/action/datasets/dataset_rlds.py
"""

import json
import os
import random
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import torch

try:
    import pyarrow.parquet as pq
except ImportError:
    raise ImportError(
        "pyarrow is required for RLDS dataset support. "
        "Please install it with: pip install pyarrow"
    )
from decord import VideoReader, cpu
from torch.utils.data import Dataset
from torchvision import transforms as T
from tqdm import tqdm

from cosmos_predict2._src.imaginaire.utils.dataset_utils import Resize_Preprocess, ToTensorVideo


class RLDSMetadataParser:
    """Parser for RLDS format metadata files.

    Reads and parses:
    - meta/info.json: dataset features, data_path pattern, video_path pattern
    - meta/episodes.jsonl: episode metadata (length, tasks, episode_index)
    - meta/tasks.jsonl: task descriptions
    """

    def __init__(self, dataset_path: str):
        """Initialize the metadata parser.

        Args:
            dataset_path: Root path of the RLDS dataset
        """
        self.dataset_path = dataset_path
        self.meta_path = os.path.join(dataset_path, "meta")

        self.info = self._load_info()
        self.episodes = self._load_episodes()
        self.tasks = self._load_tasks()

    def _load_info(self) -> Dict:
        """Load meta/info.json."""
        info_path = os.path.join(self.meta_path, "info.json")
        with open(info_path, "r") as f:
            return json.load(f)

    def _load_episodes(self) -> List[Dict]:
        """Load meta/episodes.jsonl."""
        episodes_path = os.path.join(self.meta_path, "episodes.jsonl")
        episodes = []
        with open(episodes_path, "r") as f:
            for line in f:
                if line.strip():
                    episodes.append(json.loads(line))
        return episodes

    def _load_tasks(self) -> Dict[int, str]:
        """Load meta/tasks.jsonl and return task_index -> task mapping."""
        tasks_path = os.path.join(self.meta_path, "tasks.jsonl")
        tasks = {}
        with open(tasks_path, "r") as f:
            for line in f:
                if line.strip():
                    task_data = json.loads(line)
                    tasks[task_data["task_index"]] = task_data["task"]
        return tasks

    @property
    def data_path_pattern(self) -> str:
        """Get data path pattern from info.json."""
        return self.info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")

    @property
    def video_path_pattern(self) -> str:
        """Get video path pattern from info.json."""
        return self.info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")

    @property
    def chunks_size(self) -> int:
        """Get chunk size from info.json."""
        return self.info.get("chunks_size", 1000)

    @property
    def fps(self) -> int:
        """Get FPS from info.json."""
        return self.info.get("fps", 30)

    @property
    def features(self) -> Dict:
        """Get features from info.json."""
        return self.info.get("features", {})

    @property
    def splits(self) -> Dict[str, str]:
        """Get splits from info.json (e.g., {'train': '0:118741'})."""
        return self.info.get("splits", {})

    def get_data_path(self, episode_index: int) -> str:
        """Get parquet file path for an episode.

        Args:
            episode_index: Episode index

        Returns:
            Full path to the parquet file
        """
        episode_chunk = episode_index // self.chunks_size
        path = self.data_path_pattern.format(
            episode_chunk=episode_chunk,
            episode_index=episode_index
        )
        return os.path.join(self.dataset_path, path)

    def get_video_path(self, episode_index: int, video_key: str) -> str:
        """Get video file path for an episode and camera.

        Args:
            episode_index: Episode index
            video_key: Camera key (e.g., "observation.image.hand")

        Returns:
            Full path to the video file
        """
        episode_chunk = episode_index // self.chunks_size
        path = self.video_path_pattern.format(
            episode_chunk=episode_chunk,
            episode_index=episode_index,
            video_key=video_key
        )
        return os.path.join(self.dataset_path, path)

    def get_episode_length(self, episode_index: int) -> int:
        """Get the number of frames in an episode.

        Args:
            episode_index: Episode index

        Returns:
            Number of frames in the episode
        """
        for episode in self.episodes:
            if episode["episode_index"] == episode_index:
                return episode["length"]
        raise ValueError(f"Episode {episode_index} not found")

    def get_episode_tasks(self, episode_index: int) -> List[str]:
        """Get task descriptions for an episode.

        Args:
            episode_index: Episode index

        Returns:
            List of task descriptions
        """
        for episode in self.episodes:
            if episode["episode_index"] == episode_index:
                return episode.get("tasks", [])
        return []


class Dataset_RLDS(Dataset):
    """Dataset class for loading RLDS format (LeRobot) robot action-conditional data.

    This dataset loads robot trajectories from RLDS format datasets consisting of:
    - Parquet files with action data (action.relative)
    - MP4 video files organized by camera key

    The RLDS format stores actions directly in parquet files, unlike Bridge format
    which requires computing actions from state differences.
    """

    def __init__(
        self,
        dataset_path: str,
        video_size: List[int],
        fps_downsample_ratio: int,
        num_action_per_chunk: int,
        camera_key: str = "observation.image.hand",
        action_key: str = "action.relative",
        action_dim: int = 11,
        mode: str = "train",
        val_start_frame_interval: int = 1,
        debug: bool = False,
        normalize: bool = False,
        load_t5_embeddings: bool = False,
        load_action: bool = True,
        action_scale: Optional[List[float]] = None,
    ):
        """Initialize the RLDS dataset.

        Args:
            dataset_path: Root path of the RLDS dataset
            video_size: Target size [H, W] for video frames
            fps_downsample_ratio: Interval between sampled frames
            num_action_per_chunk: Number of action frames per sequence
            camera_key: Camera key to use (e.g., "observation.image.hand")
            action_key: Action key in parquet (e.g., "action.relative")
            action_dim: Dimension of action vector (11 for action.relative)
            mode: Dataset mode - "train" or "val"
            val_start_frame_interval: Frame sampling interval for validation
            debug: If True, only loads subset of data
            normalize: Whether to normalize video frames to [-1, 1]
            load_t5_embeddings: Whether to load T5 embeddings
            load_action: Whether to load actions
            action_scale: Per-dimension scaling factors for actions
        """
        super().__init__()

        self.dataset_path = dataset_path
        self.video_size = video_size
        self.fps_downsample_ratio = fps_downsample_ratio
        self.num_action_per_chunk = num_action_per_chunk
        self.sequence_length = 1 + num_action_per_chunk
        self.camera_key = camera_key
        self.action_key = action_key
        self.action_dim = action_dim
        self.mode = mode
        self.normalize = normalize
        self.load_t5_embeddings = load_t5_embeddings
        self.load_action = load_action

        # Start frame interval depends on mode
        if mode == "train":
            self.start_frame_interval = 1
        else:
            self.start_frame_interval = val_start_frame_interval

        # Action scaling (default: no scaling)
        if action_scale is None:
            self.c_act_scaler = np.ones(action_dim, dtype=float)
        else:
            self.c_act_scaler = np.array(action_scale, dtype=float)

        # Load metadata
        self.metadata = RLDSMetadataParser(dataset_path)

        # Filter episodes by split
        self.episodes = self._filter_episodes_by_split()
        print(f"[Dataset_RLDS] {len(self.episodes)} episodes for {mode}")

        # Generate samples
        self.samples = self._init_sequences()
        self.samples = sorted(self.samples, key=lambda x: (x["episode_index"], x["frame_ids"][0]))

        if debug:
            self.samples = self.samples[:10]

        # If dataset is too small for distributed training, repeat samples
        # to ensure each GPU gets at least one full batch.
        if len(self.samples) > 0:
            import math
            min_samples = int(os.environ.get("MIN_DATASET_SAMPLES", "0"))
            if min_samples > 0 and len(self.samples) < min_samples:
                repeat_factor = math.ceil(min_samples / len(self.samples))
                print(f"[Dataset_RLDS] Repeating {len(self.samples)} samples x{repeat_factor} to reach {min_samples}")
                self.samples = self.samples * repeat_factor

        print(f"[Dataset_RLDS] {len(self.samples)} samples in total for {mode}")

        # Transforms
        self.transform = T.Compose([T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)])
        self.preprocess = T.Compose([
            ToTensorVideo(),
            Resize_Preprocess(tuple(video_size)),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
        self.not_norm_preprocess = T.Compose([
            ToTensorVideo(),
            Resize_Preprocess(tuple(video_size)),
        ])

        self.wrong_number = 0

        # Episode data cache
        self._episode_cache = {}

    def _filter_episodes_by_split(self) -> List[Dict]:
        """Filter episodes based on the train/val split in info.json."""
        splits = self.metadata.splits

        if self.mode not in splits:
            # If no split defined, use all episodes for train, none for val
            if self.mode == "train":
                candidates = self.metadata.episodes
            else:
                # For val mode without split, use last 10% of episodes
                all_episodes = self.metadata.episodes
                val_start = int(len(all_episodes) * 0.9)
                candidates = all_episodes[val_start:]
        else:
            # Parse split range (e.g., "0:118741")
            split_range = splits[self.mode]
            if ":" in split_range:
                start, end = split_range.split(":")
                start = int(start) if start else 0
                end = int(end) if end else len(self.metadata.episodes)
            else:
                # Single number means end index
                start = 0
                end = int(split_range)

            # Filter episodes by index range
            candidates = [ep for ep in self.metadata.episodes if start <= ep["episode_index"] < end]

        # Filter out episodes whose data files don't exist on disk
        valid = []
        for ep in candidates:
            parquet_path = self.metadata.get_data_path(ep["episode_index"])
            if os.path.exists(parquet_path):
                valid.append(ep)
        if len(valid) < len(candidates):
            print(f"[Dataset_RLDS] Filtered {len(candidates)} -> {len(valid)} episodes (missing data files skipped)")
        return valid

    def _init_sequences(self) -> List[Dict]:
        """Generate sample sequences from episodes."""
        samples = []

        with ThreadPoolExecutor(32) as executor:
            future_to_episode = {
                executor.submit(self._process_episode, episode): episode
                for episode in self.episodes
            }
            for future in tqdm(as_completed(future_to_episode), total=len(self.episodes), desc="Init sequences"):
                samples.extend(future.result())

        return samples

    def _process_episode(self, episode: Dict) -> List[Dict]:
        """Process a single episode to generate samples."""
        samples = []
        episode_index = episode["episode_index"]
        n_frames = episode["length"]

        for frame_i in range(0, n_frames, self.start_frame_interval):
            sample = {
                "episode_index": episode_index,
                "frame_ids": [],
            }

            curr_frame_i = frame_i
            while True:
                if curr_frame_i > (n_frames - 1):
                    break
                sample["frame_ids"].append(curr_frame_i)
                if len(sample["frame_ids"]) == self.sequence_length:
                    break
                curr_frame_i += self.fps_downsample_ratio

            # Only include samples with full sequence length
            if len(sample["frame_ids"]) == self.sequence_length:
                samples.append(sample)

        return samples

    def __len__(self):
        return len(self.samples)

    def __str__(self):
        return f"Dataset_RLDS: {len(self.samples)} samples from {self.dataset_path}"

    @lru_cache(maxsize=100)
    def _load_episode_data(self, episode_index: int):
        """Load parquet data for an episode with caching.

        Args:
            episode_index: Episode index

        Returns:
            PyArrow table with episode data
        """
        parquet_path = self.metadata.get_data_path(episode_index)
        return pq.read_table(parquet_path)

    def _load_video(self, video_path: str, frame_ids: List[int]) -> np.ndarray:
        """Load video frames using decord.

        Args:
            video_path: Path to video file
            frame_ids: Frame indices to load

        Returns:
            Numpy array of frames [T, H, W, C]
        """
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
        assert (np.array(frame_ids) < len(vr)).all(), f"Frame IDs {frame_ids} exceed video length {len(vr)}"
        assert (np.array(frame_ids) >= 0).all(), f"Frame IDs {frame_ids} contain negative values"
        vr.seek(0)
        frame_data = vr.get_batch(frame_ids).asnumpy()
        return frame_data

    def _extract_actions(self, episode_data, frame_ids: List[int]) -> torch.Tensor:
        """Extract actions from parquet data.

        Args:
            episode_data: PyArrow table with episode data
            frame_ids: Frame indices to extract actions for

        Returns:
            Action tensor [T-1, action_dim]
        """
        action_column = episode_data[self.action_key].to_pylist()

        # Extract actions for frames [1, sequence_length) (actions after each frame)
        actions = np.zeros((self.sequence_length - 1, self.action_dim), dtype=np.float32)

        for i in range(1, self.sequence_length):
            frame_idx = frame_ids[i]
            action = np.array(action_column[frame_idx], dtype=np.float32)
            actions[i - 1] = action

        return torch.from_numpy(actions)

    def _get_task_description(self, episode_index: int) -> str:
        """Get task description for an episode.

        Args:
            episode_index: Episode index

        Returns:
            Task description string
        """
        tasks = self.metadata.get_episode_tasks(episode_index)
        if tasks:
            return " ".join(tasks)
        return ""

    def __getitem__(self, index: int) -> Dict:
        """Get a sample from the dataset.

        Args:
            index: Sample index

        Returns:
            Dictionary with:
                - video: [C, T, H, W] uint8 tensor
                - action: [T-1, action_dim] float32 tensor (scaled)
                - __key__: Unique sample identifier
                - annotation_file: Parquet file path
                - t5_text_embeddings: [512, 1024] bfloat16 tensor
                - t5_text_mask: [512] int64 tensor
                - ai_caption: Task description
                - fps: Frames per second
                - image_size: [4] tensor
                - num_frames: Number of frames
                - padding_mask: [1, 256, 256] tensor
        """
        if self.mode != "train":
            np.random.seed(index)
            random.seed(index)

        try:
            sample = self.samples[index]
            episode_index = sample["episode_index"]
            frame_ids = sample["frame_ids"]

            # Load episode data
            episode_data = self._load_episode_data(episode_index)

            data = {}

            # Load video frames
            video_path = self.metadata.get_video_path(episode_index, self.camera_key)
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
            data["video"] = video.to(dtype=torch.uint8)

            # Load actions
            if self.load_action:
                actions = self._extract_actions(episode_data, frame_ids)
                actions = actions * self.c_act_scaler
                data["action"] = actions.float()

            # Metadata
            parquet_path = self.metadata.get_data_path(episode_index)
            data["annotation_file"] = parquet_path
            data["__key__"] = f"episode_{episode_index:06d}_frame_{frame_ids[0]:06d}"

            # T5 embeddings (placeholder)
            if self.load_t5_embeddings:
                # TODO: Load actual T5 embeddings if available
                data["t5_text_embeddings"] = torch.zeros(512, 1024, dtype=torch.bfloat16).cuda()
            else:
                data["t5_text_embeddings"] = torch.zeros(512, 1024, dtype=torch.bfloat16).cuda()

            data["ai_caption"] = self._get_task_description(episode_index)
            data["t5_text_mask"] = torch.ones(512, dtype=torch.int64).cuda()
            data["fps"] = 4
            data["image_size"] = 256 * torch.ones(4).cuda()
            data["num_frames"] = self.sequence_length
            data["padding_mask"] = torch.zeros(1, 256, 256).cuda()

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
    PYTHONPATH=. python cosmos_predict2/_src/predict2/action/datasets/dataset_rlds.py
    """

    # Test with the RLDS dataset
    dataset_path = "datasets/"

    dataset = Dataset_RLDS(
        dataset_path=dataset_path,
        video_size=[480, 640],
        fps_downsample_ratio=1,
        num_action_per_chunk=12,
        camera_key="observation.image.hand",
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
        print(f"  __key__: {sample['__key__']}")
        print(f"  ai_caption: {sample['ai_caption']}")
        print(f"  Time: {end_time - start_time:.3f}s")

    print("\n--- Interactive debugging ---")
    from IPython import embed
    embed()
