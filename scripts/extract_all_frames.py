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
Extract all frames from a video file and save them as images.

Example command:
    python -m scripts.extract_all_frames --video_path path/to/video.mp4 --output_dir path/to/output
"""

import argparse
import os

import imageio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract all frames from a video file")
    parser.add_argument(
        "--video_path",
        type=str,
        required=True,
        help="Path to the input video file (.mp4)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Path to the output directory for frames. If not specified, creates a directory with the video name.",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="jpg",
        choices=["jpg", "png"],
        help="Output image format (default: jpg)",
    )
    return parser.parse_args()


def extract_all_frames(video_path: str, output_dir: str, image_format: str = "jpg") -> int:
    """
    Extract all frames from a video file and save them as images.

    Args:
        video_path: Path to the input video file.
        output_dir: Path to the output directory.
        image_format: Output image format (jpg or png).

    Returns:
        Number of frames extracted.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    os.makedirs(output_dir, exist_ok=True)

    reader = imageio.get_reader(video_path)
    metadata = reader.get_meta_data()

    print(f"Video: {video_path}")
    print(f"Resolution: {metadata.get('size', 'unknown')}")
    print(f"FPS: {metadata.get('fps', 'unknown')}")
    print(f"Duration: {metadata.get('duration', 'unknown')} seconds")
    print(f"Output directory: {output_dir}")
    print("Extracting frames...")

    frame_count = 0
    for frame_count, frame in enumerate(reader):
        output_path = os.path.join(output_dir, f"frame_{frame_count:04d}.{image_format}")
        imageio.v3.imwrite(output_path, frame)

        if (frame_count + 1) % 100 == 0:
            print(f"  Processed {frame_count + 1} frames...")

    frame_count += 1  # Convert from 0-indexed to count
    print(f"Done! Extracted {frame_count} frames to {output_dir}")

    return frame_count


def main() -> None:
    args = parse_args()

    video_path = args.video_path
    output_dir = args.output_dir

    if output_dir is None:
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        video_dir = os.path.dirname(video_path) or "."
        output_dir = os.path.join(video_dir, f"{video_basename}_frames")

    extract_all_frames(video_path, output_dir, args.format)


if __name__ == "__main__":
    main()
