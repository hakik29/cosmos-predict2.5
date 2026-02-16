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
Prepare CEM input data from Bridge dataset.

This script extracts start and goal frames from a video, along with
action and state data from the annotation JSON, and saves them as a .npz file.

Example command:
    python -m scripts.prepare_cem_input --folder_id 0 --start_frame 1 --goal_frame 14

    # With custom output path
    python -m scripts.prepare_cem_input --folder_id 0 --start_frame 1 --goal_frame 14 --output_path ./cem_data.npz
"""

import argparse
import json
import os

import imageio
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CEM input data from Bridge dataset")
    parser.add_argument(
        "--folder_id",
        type=str,
        required=True,
        help="Folder ID (numeric folder name in videos/test/)",
    )
    parser.add_argument(
        "--start_frame",
        type=int,
        required=True,
        help="Start frame index (0-indexed)",
    )
    parser.add_argument(
        "--goal_frame",
        type=int,
        required=True,
        help="Goal frame index (0-indexed)",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="assets/action_conditioned/basic/bridge",
        help="Root directory of the Bridge dataset",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output path for the .npz file. If not specified, saves to cem/data.npz",
    )
    return parser.parse_args()


def prepare_cem_input(
    folder_id: str,
    start_frame: int,
    goal_frame: int,
    dataset_root: str,
    output_path: str | None = None,
) -> str:
    """
    Prepare CEM input data.

    Args:
        folder_id: Folder ID (numeric folder name).
        start_frame: Start frame index (0-indexed).
        goal_frame: Goal frame index (0-indexed).
        dataset_root: Root directory of the Bridge dataset.
        output_path: Output path for the .npz file.

    Returns:
        Path to the saved .npz file.
    """
    # Validate frame indices
    if start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {start_frame}")
    if goal_frame <= start_frame:
        raise ValueError(f"goal_frame ({goal_frame}) must be > start_frame ({start_frame})")

    # Construct paths
    video_path = os.path.join(dataset_root, "videos", "test", folder_id, "rgb.mp4")
    annotation_path = os.path.join(dataset_root, "annotation", "test", f"{folder_id}.json")

    # Check if files exist
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not os.path.exists(annotation_path):
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    # Load annotation JSON
    print(f"Loading annotation from: {annotation_path}")
    with open(annotation_path, "r") as f:
        annotation = json.load(f)

    # Extract action and state data
    actions = np.array(annotation["action"])
    states = np.array(annotation["state"])

    print(f"Total actions: {len(actions)}, Total states: {len(states)}")

    # Validate frame indices against data length
    if goal_frame >= len(actions):
        raise ValueError(
            f"goal_frame ({goal_frame}) exceeds available actions ({len(actions)})"
        )
    if goal_frame >= len(states):
        raise ValueError(
            f"goal_frame ({goal_frame}) exceeds available states ({len(states)})"
        )

    # Extract frames from video
    print(f"Extracting frames from: {video_path}")
    reader = imageio.get_reader(video_path)

    start_image = None
    goal_image = None

    for i, frame in enumerate(reader):
        if i == start_frame:
            start_image = frame
            print(f"  Extracted start frame {start_frame}: shape={frame.shape}")
        elif i == goal_frame:
            goal_image = frame
            print(f"  Extracted goal frame {goal_frame}: shape={frame.shape}")
            break

    reader.close()

    if start_image is None:
        raise ValueError(f"Could not extract start frame {start_frame}")
    if goal_image is None:
        raise ValueError(f"Could not extract goal frame {goal_frame}")

    # Extract action and state sequences (start_frame to goal_frame inclusive)
    action_sequence = actions[start_frame : goal_frame + 1]
    state_sequence = states[start_frame : goal_frame + 1]

    print(f"Action sequence shape: {action_sequence.shape}")
    print(f"State sequence shape: {state_sequence.shape}")

    # Prepare output path
    if output_path is None:
        output_dir = os.path.join(dataset_root, "cem", folder_id)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "data.npz")
    else:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    # Save as .npz
    np.savez(
        output_path,
        start_image=start_image,
        goal_image=goal_image,
        action=action_sequence,
        state=state_sequence,
        # Metadata
        folder_id=folder_id,
        start_frame=start_frame,
        goal_frame=goal_frame,
    )

    print(f"\nSaved CEM input data to: {output_path}")
    print(f"  - start_image: {start_image.shape}")
    print(f"  - goal_image: {goal_image.shape}")
    print(f"  - action: {action_sequence.shape}")
    print(f"  - state: {state_sequence.shape}")

    return output_path


def main() -> None:
    args = parse_args()

    prepare_cem_input(
        folder_id=args.folder_id,
        start_frame=args.start_frame,
        goal_frame=args.goal_frame,
        dataset_root=args.dataset_root,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
