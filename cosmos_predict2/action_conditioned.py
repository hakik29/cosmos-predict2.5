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
Action-conditioned video generation inference.
"""

import json
import os
from glob import glob
from typing import Optional

import mediapy
import numpy as np
import torch
import torchvision
from loguru import logger
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from cosmos_predict2._src.imaginaire.utils import distributed
from cosmos_predict2._src.predict2.action.datasets.dataset_utils import euler2rotm, rotm2euler, rotm2quat
from cosmos_predict2._src.predict2.inference.video2world import (
    Video2WorldInference,
)
from cosmos_predict2.action_conditioned_config import (
    ActionConditionedInferenceArguments,
    ActionConditionedSetupArguments,
)
from cosmos_predict2.config import MODEL_CHECKPOINTS, VIDEO_EXTENSIONS


def _get_robot_states(label, state_key="state", gripper_key="continuous_gripper_state"):
    """
    Extracts the robot arm and gripper states from the label dictionary for the specified frame indices.

    Args:
        label (dict): Dictionary containing robot state information, with keys "state" and "continuous_gripper_state".
        state_key (str): Key for robot state in the dictionary.
        gripper_key (str): Key for gripper state in the dictionary.

    Returns:
        tuple:
            - np.ndarray: Array of arm states for the selected frames, shape (len(frame_ids), state_dim).
            - np.ndarray: Array of gripper states for the selected frames, shape (len(frame_ids),).
    """
    all_states = np.array(label[state_key])
    all_cont_gripper_states = np.array(label[gripper_key])

    return all_states, all_cont_gripper_states


def _get_actions(arm_states, gripper_states, sequence_length, use_quat=False):
    """
    Compute the relative actions between consecutive robot states.

    Args:
        arm_states (np.ndarray): Array of arm states with shape (sequence_length, 6), where each state contains
            [x, y, z, roll, pitch, yaw] or similar.
        gripper_states (np.ndarray): Array of gripper states with shape (sequence_length,).
        sequence_length (int): Number of states in the sequence.
        use_quat (bool): If True, represent rotation as quaternion; otherwise, use Euler angles.

    Returns:
        np.ndarray: Array of actions with shape (sequence_length - 1, 7), where each action contains
            [relative_xyz (3), relative_rotation (3), gripper_state (1)].
    """
    if use_quat:
        action = np.zeros((sequence_length - 1, 8))
    else:
        action = np.zeros((sequence_length - 1, 7))

    for k in range(1, sequence_length):
        prev_xyz = arm_states[k - 1, 0:3]
        prev_rpy = arm_states[k - 1, 3:6]
        prev_rotm = euler2rotm(prev_rpy)
        curr_xyz = arm_states[k, 0:3]
        curr_rpy = arm_states[k, 3:6]
        curr_gripper = gripper_states[k]
        curr_rotm = euler2rotm(curr_rpy)
        rel_xyz = np.dot(prev_rotm.T, curr_xyz - prev_xyz)
        rel_rotm = prev_rotm.T @ curr_rotm

        if use_quat:
            rel_rot = rotm2quat(rel_rotm)
            action[k - 1, 0:3] = rel_xyz
            action[k - 1, 3:7] = rel_rot
            action[k - 1, 7] = curr_gripper
        else:
            rel_rot = rotm2euler(rel_rotm)
            action[k - 1, 0:3] = rel_xyz
            action[k - 1, 3:6] = rel_rot
            action[k - 1, 6] = curr_gripper
    return action  # (l - 1, act_dim)


def get_action_sequence_from_states(
    data,
    fps_downsample_ratio=1,
    use_quat=False,
    state_key="state",
    gripper_scale=1.0,
    gripper_key="continuous_gripper_state",
    action_scaler=20.0,
):
    """
    Get the action sequence from the states.
    """
    arm_states, cont_gripper_states = _get_robot_states(data, state_key, gripper_key)
    actions = _get_actions(
        arm_states[::fps_downsample_ratio],
        cont_gripper_states[::fps_downsample_ratio],
        len(data[state_key][::fps_downsample_ratio]),
        use_quat=use_quat,
    )
    actions *= np.array(
        [action_scaler, action_scaler, action_scaler, action_scaler, action_scaler, action_scaler, gripper_scale]
    )

    return actions


def load_default_action_fn():
    """
    Default action loading function that processes robot states into actions.
    """

    def load_fn(
        json_data: dict,
        video_path: str,
        args: ActionConditionedInferenceArguments,
    ) -> dict:
        """
        Load action data from JSON and prepare it for inference.

        Args:
            json_data: JSON data containing robot states
            video_path: Path to the video file
            args: Inference arguments

        Returns:
            Dictionary containing actions, video data, and metadata
        """
        # Get action sequence from states
        actions = get_action_sequence_from_states(
            json_data,
            fps_downsample_ratio=args.fps_downsample_ratio,
            state_key=args.state_key,
            gripper_scale=args.gripper_scale,
            gripper_key=args.gripper_key,
            action_scaler=args.action_scaler,
            use_quat=args.use_quat,
        )

        # Load video
        video_array = mediapy.read_video(video_path)
        img_array = video_array[args.start_frame_idx]

        # Resize if specified
        if args.resolution != "none":
            try:
                h, w = map(int, args.resolution.split(","))
                img_array = mediapy.resize_image(img_array, (h, w))
            except Exception as e:
                logger.warning(f"Failed to resize image to {args.resolution}: {e}")

        return {
            "actions": actions,
            "initial_frame": img_array,
            "video_array": video_array,
            "video_path": video_path,
        }

    return load_fn


def load_callable(name: str):
    """Load a callable function from a module path string."""
    from importlib import import_module

    idx = name.rfind(".")
    assert idx > 0, "expected <module_name>.<identifier>"
    module_name = name[0:idx]
    fn_name = name[idx + 1 :]

    module = import_module(module_name)
    fn = getattr(module, fn_name)
    return fn


def get_video_id(img_path: str):
    """Extract video ID from image path by removing directory and extension."""
    return img_path.split("/")[-1].split(".")[0]


def _compute_latent_l2(
    gt_frames: np.ndarray,
    gen_frames: np.ndarray,
    video2world_cli: Video2WorldInference,
) -> float:
    """Compute L2 distance in latent space between GT and generated video frames.

    Args:
        gt_frames: Ground truth video, shape (T, H, W, C) uint8.
        gen_frames: Generated video, shape (T, H, W, C) uint8.
        video2world_cli: Inference handler with access to tokenizer.

    Returns:
        Root mean squared L2 distance in latent space, or NaN if too few frames.
    """
    # The WAN2 tokenizer encoder processes video in chunks of temporal_window=4
    # frames after the first frame (wan2pt1.py:509).  Its downsample3d layers
    # use CausalConv3d(kernel=3, stride=2) which requires each chunk to be
    # exactly 4 frames; a remainder chunk of 1-3 frames causes the temporal
    # dimension to drop below the kernel size.
    # To avoid this, truncate to T = 4k + 1 (k >= 1), i.e. T in {5, 9, 13, …}.
    T = min(gt_frames.shape[0], gen_frames.shape[0])
    valid_T = ((T - 1) // 4) * 4 + 1  # largest 4k+1 <= T
    # Clamp to the tokenizer's video_mean temporal capacity to avoid size mismatch.
    max_latent_frames = video2world_cli.model.tokenizer.model.video_mean.shape[2]
    max_input_frames = (max_latent_frames - 1) * 4 + 1
    valid_T = min(valid_T, max_input_frames)
    if valid_T < 5:
        logger.warning(
            f"Latent L2: need at least 5 frames for encoder, got {T}. Skipping."
        )
        return float("nan")
    gt_frames = gt_frames[:valid_T]
    gen_frames = gen_frames[:valid_T]

    tokenizer = video2world_cli.model.tokenizer

    # Ensure encoder is on GPU
    encoder_was_on_cpu = False
    if hasattr(tokenizer, "encoder") and tokenizer.encoder is not None:
        try:
            param = next(tokenizer.encoder.parameters(), None)
            if param is not None and not param.is_cuda:
                encoder_was_on_cpu = True
                tokenizer.encoder = tokenizer.encoder.to("cuda")
        except StopIteration:
            pass

    try:
        # Convert (T, H, W, C) uint8 -> (1, C, T, H, W) float [-1, 1]
        gt_tensor = (
            torch.from_numpy(gt_frames.copy())
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .float()
            / 127.5
            - 1.0
        )
        gen_tensor = (
            torch.from_numpy(gen_frames.copy())
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .float()
            / 127.5
            - 1.0
        )

        gt_tensor = gt_tensor.cuda()
        gen_tensor = gen_tensor.cuda()

        with torch.no_grad():
            try:
                # Try encoding the full video at once
                gt_latent = video2world_cli.model.encode(gt_tensor)
                gen_latent = video2world_cli.model.encode(gen_tensor)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # Fallback: encode frame-by-frame
                    logger.warning("OOM during full-video encoding, falling back to per-frame encoding")
                    torch.cuda.empty_cache()
                    gt_latents = []
                    gen_latents = []
                    for t in range(gt_tensor.shape[2]):
                        gt_frame = gt_tensor[:, :, t : t + 1, :, :]
                        gen_frame = gen_tensor[:, :, t : t + 1, :, :]
                        gt_latents.append(video2world_cli.model.encode(gt_frame))
                        gen_latents.append(video2world_cli.model.encode(gen_frame))
                    gt_latent = torch.cat(gt_latents, dim=2)
                    gen_latent = torch.cat(gen_latents, dim=2)
                else:
                    raise

        latent_l2 = torch.sqrt(torch.mean((gt_latent - gen_latent) ** 2)).item()
    finally:
        # Restore encoder to CPU if it was offloaded
        if encoder_was_on_cpu:
            tokenizer.encoder = tokenizer.encoder.to("cpu")
        torch.cuda.empty_cache()

    return latent_l2


def _evaluate_video(
    gt_frames: np.ndarray,
    gen_frames: np.ndarray,
    video2world_cli: Video2WorldInference,
    video_name: str,
) -> dict:
    """Compute PSNR, SSIM, and Latent L2 between ground truth and generated video.

    Args:
        gt_frames: Ground truth video, shape (T, H, W, C) uint8.
        gen_frames: Generated video, shape (T, H, W, C) uint8.
        video2world_cli: Inference handler with access to tokenizer for Latent L2.
        video_name: Name identifier for the video.

    Returns:
        Dictionary with per-frame and averaged metrics.
    """
    # Align frame counts
    num_frames = min(len(gt_frames), len(gen_frames))
    gt = gt_frames[:num_frames]
    gen = gen_frames[:num_frames]

    # Resize GT frames if resolution differs from generated
    if gt.shape[1:3] != gen.shape[1:3]:
        gt = np.stack([mediapy.resize_image(f, (gen.shape[1], gen.shape[2])) for f in gt])

    # 1. PSNR per frame
    psnr_values = []
    for i in range(num_frames):
        psnr = peak_signal_noise_ratio(gt[i], gen[i], data_range=255)
        psnr_values.append(float(psnr))

    # 2. SSIM per frame
    ssim_values = []
    for i in range(num_frames):
        ssim = structural_similarity(gt[i], gen[i], data_range=255, channel_axis=2)
        ssim_values.append(float(ssim))

    # 3. Latent L2
    latent_l2 = _compute_latent_l2(gt, gen, video2world_cli)

    metrics = {
        "video_name": video_name,
        "num_frames": num_frames,
        "psnr_per_frame": psnr_values,
        "psnr_mean": float(np.mean(psnr_values)),
        "ssim_per_frame": ssim_values,
        "ssim_mean": float(np.mean(ssim_values)),
        "latent_l2": latent_l2,
    }

    logger.info(
        f"[Eval] {video_name}: PSNR={metrics['psnr_mean']:.2f}, "
        f"SSIM={metrics['ssim_mean']:.4f}, Latent_L2={metrics['latent_l2']:.4f}"
    )

    return metrics


def _generate_video_from_actions(
    video2world_cli: Video2WorldInference,
    actions: np.ndarray,
    img_array: np.ndarray,
    inference_args: ActionConditionedInferenceArguments,
    img_name: str,
    rank0: bool,
) -> np.ndarray | None:
    """Run the chunk-by-chunk generation loop for a single sample.

    This function is format-independent: it only needs actions and an initial frame.

    Args:
        video2world_cli: The initialized inference handler.
        actions: Action array of shape [N, action_dim].
        img_array: Initial frame as numpy array (H, W, 3).
        inference_args: Inference arguments.
        img_name: Base name for the output video file.
        rank0: Whether this is rank 0 (for saving output in distributed mode).

    Returns:
        Generated video as numpy array (T, H, W, C) uint8, or None if skipped.
    """
    frames = [img_array]
    chunk_video = []

    video_name = str(inference_args.save_root / f"{img_name.replace('.jpg', '.mp4')}")
    chunk_video_name = str(inference_args.save_root / f"{img_name}_chunk.mp4")
    logger.info(f"Saving video to {video_name}")
    if os.path.exists(chunk_video_name):
        logger.info(f"Video already exists: {chunk_video_name}")
        if inference_args.evaluate:
            # Load existing video for evaluation
            return mediapy.read_video(chunk_video_name)
        return None

    for i in range(inference_args.start_frame_idx, len(actions), inference_args.chunk_size):
        # Handle incomplete chunks
        actions_chunk = actions[i : i + inference_args.chunk_size]
        if actions_chunk.shape[0] != inference_args.chunk_size:
            pad_len = inference_args.chunk_size - actions_chunk.shape[0]
            if pad_len > 0:
                action_shape = list(actions.shape[1:])
                pad_shape = [pad_len] + action_shape
                pad_actions = np.zeros(pad_shape, dtype=actions.dtype)
                actions_chunk = np.concatenate([actions_chunk, pad_actions], axis=0)

        # Convert img_array to tensor and prepare video input
        # pyrefly: ignore  # implicit-import
        img_tensor = torchvision.transforms.functional.to_tensor(img_array).unsqueeze(0)
        num_video_frames = actions_chunk.shape[0] + 1
        vid_input = torch.cat(
            [img_tensor, torch.zeros_like(img_tensor).repeat(num_video_frames - 1, 1, 1, 1)], dim=0
        )
        vid_input = (vid_input * 255.0).to(torch.uint8)
        vid_input = vid_input.unsqueeze(0).permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)

        # Resolve text prompt: when enable_text_conditioning=False, use empty string
        # so that the text embedding is effectively zero (no text conditioning).
        text_prompt = (inference_args.prompt or "") if inference_args.enable_text_conditioning else ""

        # Call generate_vid2world
        video = video2world_cli.generate_vid2world(
            prompt=text_prompt,
            input_path=vid_input,
            action=torch.from_numpy(actions_chunk).float()
            if isinstance(actions_chunk, np.ndarray)
            else actions_chunk,
            guidance=inference_args.guidance,
            num_video_frames=num_video_frames,
            num_latent_conditional_frames=inference_args.num_latent_conditional_frames,
            resolution=inference_args.resolution,
            seed=i,
            negative_prompt=inference_args.negative_prompt,
        )
        # Extract next frame and video from result
        video_normalized = (video - (-1)) / (1 - (-1))
        video_clamped = (
            (torch.clamp(video_normalized[0], 0, 1) * 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        )
        next_img_array = video_clamped[-1]  # Last frame is the next frame
        frames.append(next_img_array)
        img_array = next_img_array
        chunk_video.append(video_clamped)

        if inference_args.single_chunk:
            break

    chunk_list = [chunk_video[0]] + [
        chunk_video[i][: inference_args.chunk_size] for i in range(1, len(chunk_video))
    ]
    chunk_video = np.concatenate(chunk_list, axis=0)
    if inference_args.single_chunk:
        chunk_video_name = str(inference_args.save_root / f"{img_name}_single_chunk.mp4")
    else:
        chunk_video_name = str(inference_args.save_root / f"{img_name}_chunk.mp4")

    if rank0:
        mediapy.write_video(chunk_video_name, chunk_video, fps=inference_args.save_fps)
        logger.info(f"Saved video to {chunk_video_name}")

    return chunk_video


def _run_bridge_inference(
    video2world_cli: Video2WorldInference,
    inference_args: ActionConditionedInferenceArguments,
    rank0: bool,
) -> list[dict]:
    """Run inference using Bridge format data (JSON annotations + video files).

    Returns:
        List of per-video evaluation metric dicts (empty if evaluate=False).
    """
    all_metrics = []

    # Load action loading function
    action_load_fn = load_callable(inference_args.action_load_fn)

    # Get input video and annotation paths
    input_video_path = inference_args.input_root
    input_json_path = inference_args.input_root / inference_args.input_json_sub_folder
    input_json_list = glob(str(input_json_path / "*.json"))

    # Process each file in the input directory
    for annotation_path in input_json_list[inference_args.start : inference_args.end]:
        with open(annotation_path, "r") as f:
            json_data = json.load(f)

        # Convert camera_id to integer if it's a string and can be converted to an integer
        camera_id = (
            int(inference_args.camera_id)
            if isinstance(inference_args.camera_id, str) and inference_args.camera_id.isdigit()
            else inference_args.camera_id
        )

        if isinstance(json_data["videos"][camera_id], dict):
            video_path = str(input_video_path / json_data["videos"][camera_id]["video_path"])
        else:
            video_path = str(input_video_path / json_data["videos"][camera_id])

        # Load action data using the configured function
        action_data = action_load_fn()(json_data, video_path, inference_args)
        actions = action_data["actions"]
        img_array = action_data["initial_frame"]

        img_name = annotation_path.split("/")[-1].split(".")[0]

        gen_video = _generate_video_from_actions(
            video2world_cli, actions, img_array, inference_args, img_name, rank0
        )

        # Evaluate if requested
        if inference_args.evaluate and gen_video is not None and rank0:
            # Extract GT frames at downsampled indices
            video_array = action_data.get("video_array")
            if video_array is None:
                vp = action_data.get("video_path", video_path)
                video_array = mediapy.read_video(vp)

            gt_frames = video_array[
                inference_args.start_frame_idx :: inference_args.fps_downsample_ratio
            ]

            # Resize GT frames to match generated resolution if needed
            if inference_args.resolution != "none":
                try:
                    h, w = map(int, inference_args.resolution.split(","))
                    gt_frames = np.stack(
                        [mediapy.resize_image(f, (h, w)) for f in gt_frames]
                    )
                except Exception as e:
                    logger.warning(f"Failed to resize GT frames: {e}")

            metrics = _evaluate_video(gt_frames, gen_video, video2world_cli, img_name)
            # Store aligned video pairs for dataset-level metrics (FID/FVD)
            num_aligned = min(len(gt_frames), len(gen_video))
            metrics["_gt_video"] = gt_frames[:num_aligned]
            metrics["_gen_video"] = gen_video[:num_aligned]
            all_metrics.append(metrics)

    return all_metrics


def _discover_rlds_episodes(input_root: str, camera_key: str) -> list[dict]:
    """Discover RLDS episodes by scanning the data/ directory for parquet files.

    Searches for parquet files in {input_root}/data/ (flat or chunked layout)
    and matches them with corresponding video files.

    Args:
        input_root: Root path of the RLDS dataset.
        camera_key: Camera key for video lookup (e.g., "observation.image.hand").

    Returns:
        Sorted list of dicts with keys: episode_name, parquet_path, video_path.
    """
    data_dir = os.path.join(input_root, "data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Collect all parquet files (flat or nested in chunk dirs)
    parquet_files = []
    for root, _dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith(".parquet"):
                parquet_files.append(os.path.join(root, f))

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    parquet_files.sort()

    # Build episode list with matching video files
    # Video lookup: try {input_root}/video/{camera_key}/ then {input_root}/videos/{camera_key}/
    # and also chunked variants
    episodes = []
    for parquet_path in parquet_files:
        episode_name = os.path.splitext(os.path.basename(parquet_path))[0]

        # Look for video in videos/{camera_key}/ directory
        video_path = None
        candidate = os.path.join(input_root, "videos", camera_key, f"{episode_name}.mp4")
        if os.path.isfile(candidate):
            video_path = candidate
        else:
            # Try chunked layout: videos/chunk-XXX/{camera_key}/episode.mp4
            rel_parquet = os.path.relpath(parquet_path, data_dir)
            chunk_dir = os.path.dirname(rel_parquet)
            if chunk_dir:
                candidate = os.path.join(input_root, "videos", chunk_dir, camera_key, f"{episode_name}.mp4")
                if os.path.isfile(candidate):
                    video_path = candidate

        if video_path is None:
            logger.warning(f"No video found for {episode_name} (camera_key={camera_key}), skipping")
            continue

        episodes.append({
            "episode_name": episode_name,
            "parquet_path": parquet_path,
            "video_path": video_path,
        })

    return episodes


def _run_rlds_inference(
    video2world_cli: Video2WorldInference,
    inference_args: ActionConditionedInferenceArguments,
    rank0: bool,
) -> list[dict]:
    """Run inference using RLDS format data (parquet actions + MP4 videos).

    Discovers episodes by scanning {input_root}/data/ for parquet files,
    loads actions from parquet and initial frames from matching video files.
    Supports both flat (data/episode_*.parquet) and chunked
    (data/chunk-XXX/episode_*.parquet) directory layouts.

    Returns:
        List of per-video evaluation metric dicts (empty if evaluate=False).
    """
    import pyarrow.parquet as pq
    from decord import VideoReader, cpu

    all_metrics = []

    input_root = str(inference_args.input_root)
    episodes = _discover_rlds_episodes(input_root, inference_args.rlds_camera_key)

    # Apply episode range filter
    start = inference_args.rlds_episode_start if inference_args.rlds_episode_start is not None else 0
    end = inference_args.rlds_episode_end if inference_args.rlds_episode_end is not None else len(episodes)
    selected_episodes = episodes[start:end]

    logger.info(f"RLDS inference: {len(selected_episodes)} episodes (index [{start}:{end}) of {len(episodes)} total)")

    # Action scaling
    if inference_args.rlds_action_scale is not None:
        action_scaler = np.array(inference_args.rlds_action_scale, dtype=np.float32)
    else:
        action_scaler = None

    for episode in selected_episodes:
        episode_name = episode["episode_name"]
        parquet_path = episode["parquet_path"]
        video_path = episode["video_path"]

        # Load actions from parquet
        table = pq.read_table(parquet_path)
        action_column = table[inference_args.rlds_action_key].to_pylist()
        n_frames = len(action_column)

        # Build frame indices matching training convention
        # Training: frame_ids built with fps_downsample_ratio stride
        # Actions: actions[i] = action_column[frame_ids[i+1]] for i = 0..len(frame_ids)-2
        frame_ids = list(range(
            inference_args.start_frame_idx,
            n_frames,
            inference_args.fps_downsample_ratio,
        ))

        if len(frame_ids) < 2:
            logger.warning(f"{episode_name}: too few frames ({len(frame_ids)}), skipping")
            continue

        # Extract actions matching training convention: actions[i] = action_column[frame_ids[i+1]]
        actions = np.array(
            [action_column[frame_ids[i + 1]] for i in range(len(frame_ids) - 1)],
            dtype=np.float32,
        )

        # Apply per-dimension scaling if provided
        if action_scaler is not None:
            actions = actions * action_scaler

        ### アクションゼロのコード ###
        # actions = np.zeros_like(actions)

        # Load initial frame from video
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
        img_array = vr[inference_args.start_frame_idx].asnumpy()  # (H, W, C) uint8

        # Resize if specified
        if inference_args.resolution != "none":
            try:
                h, w = map(int, inference_args.resolution.split(","))
                img_array = mediapy.resize_image(img_array, (h, w))
            except Exception as e:
                logger.warning(f"Failed to resize image to {inference_args.resolution}: {e}")

        gen_video = _generate_video_from_actions(
            video2world_cli, actions, img_array, inference_args, episode_name, rank0
        )

        # Evaluate if requested
        if inference_args.evaluate and gen_video is not None and rank0:
            # Extract GT frames at the same frame indices used for generation
            gt_frame_list = [vr[fid].asnumpy() for fid in frame_ids]
            gt_frames = np.stack(gt_frame_list, axis=0)

            # Resize GT frames to match generated resolution if needed
            if inference_args.resolution != "none":
                try:
                    h, w = map(int, inference_args.resolution.split(","))
                    gt_frames = np.stack(
                        [mediapy.resize_image(f, (h, w)) for f in gt_frames]
                    )
                except Exception as e:
                    logger.warning(f"Failed to resize GT frames: {e}")

            metrics = _evaluate_video(gt_frames, gen_video, video2world_cli, episode_name)
            # Store aligned video pairs for dataset-level metrics (FID/FVD)
            num_aligned = min(len(gt_frames), len(gen_video))
            metrics["_gt_video"] = gt_frames[:num_aligned]
            metrics["_gen_video"] = gen_video[:num_aligned]
            all_metrics.append(metrics)

    return all_metrics


def _discover_rlds_multiview_episodes(input_root: str, camera_keys: list[str]) -> list[dict]:
    """Discover RLDS episodes with video files for all specified cameras.

    Searches for parquet files in {input_root}/data/ and matches them with
    corresponding video files for every camera key. Only episodes that have
    video files for *all* cameras are included.

    Args:
        input_root: Root path of the RLDS dataset.
        camera_keys: List of camera keys (e.g., ["observation.image.hand", "observation.image.head"]).

    Returns:
        Sorted list of dicts with keys: episode_name, parquet_path, video_paths (dict mapping camera_key -> path).
    """
    data_dir = os.path.join(input_root, "data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    parquet_files = []
    for root, _dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith(".parquet"):
                parquet_files.append(os.path.join(root, f))

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    parquet_files.sort()

    episodes = []
    for parquet_path in parquet_files:
        episode_name = os.path.splitext(os.path.basename(parquet_path))[0]

        video_paths = {}
        all_found = True
        for cam_key in camera_keys:
            video_path = None
            # Try video/ and videos/ directories
            for video_dir_name in ["video", "videos"]:
                candidate = os.path.join(input_root, video_dir_name, cam_key, f"{episode_name}.mp4")
                if os.path.isfile(candidate):
                    video_path = candidate
                    break
                # Try chunked layout: {video_dir_name}/chunk-XXX/{cam_key}/episode.mp4
                rel_parquet = os.path.relpath(parquet_path, data_dir)
                chunk_dir = os.path.dirname(rel_parquet)
                if chunk_dir:
                    candidate = os.path.join(input_root, video_dir_name, chunk_dir, cam_key, f"{episode_name}.mp4")
                    if os.path.isfile(candidate):
                        video_path = candidate
                        break

            if video_path is None:
                logger.warning(f"No video found for {episode_name} (camera_key={cam_key}), skipping episode")
                all_found = False
                break
            video_paths[cam_key] = video_path

        if all_found:
            episodes.append({
                "episode_name": episode_name,
                "parquet_path": parquet_path,
                "video_paths": video_paths,
            })

    return episodes


_MULTIVIEW_TEXT_MODE_MAP: dict[str, Optional[list[int]]] = {
    "hand_only": [0],
    "head_only": [1],
    "both": None,   # None → all views get text (handled in generate_vid2world)
    "none": [],
}


def _generate_multiview_video_from_actions(
    video2world_cli: Video2WorldInference,
    actions: np.ndarray,
    img_arrays_per_view: list[np.ndarray],
    inference_args: ActionConditionedInferenceArguments,
    episode_name: str,
    rank0: bool,
) -> list[np.ndarray] | None:
    """Run chunk-by-chunk multiview generation.

    Constructs concatenated multiview video tensors of shape [B, C, V*T, H, W]
    and passes view_indices to the model so it can process each view correctly.

    Args:
        video2world_cli: Initialized inference handler.
        actions: Action array [N, action_dim], shared across all views.
        img_arrays_per_view: List of initial frames per view, each (H, W, C) uint8.
        inference_args: Inference arguments.
        episode_name: Episode name for output file naming.
        rank0: Whether this is rank 0 (for saving output in distributed mode).

    Returns:
        List of generated videos per view, each (T, H, W, C) uint8, or None if skipped.
    """
    n_views = len(img_arrays_per_view)
    chunk_videos_per_view: list[list[np.ndarray]] = [[] for _ in range(n_views)]

    # Check if all output files already exist
    suffix = "_single_chunk" if inference_args.single_chunk else "_chunk"
    chunk_video_names = [
        str(inference_args.save_root / f"{episode_name}_view{v}{suffix}.mp4")
        for v in range(n_views)
    ]
    if all(os.path.exists(p) for p in chunk_video_names):
        logger.info(f"All multiview videos already exist for {episode_name}")
        if inference_args.evaluate:
            return [mediapy.read_video(p) for p in chunk_video_names]
        return None

    # Current frames per view (updated after each chunk)
    current_frames = list(img_arrays_per_view)

    for i in range(inference_args.start_frame_idx, len(actions), inference_args.chunk_size):
        # Handle incomplete chunks by zero-padding
        actions_chunk = actions[i : i + inference_args.chunk_size]
        if actions_chunk.shape[0] != inference_args.chunk_size:
            pad_len = inference_args.chunk_size - actions_chunk.shape[0]
            if pad_len > 0:
                action_shape = list(actions.shape[1:])
                pad_shape = [pad_len] + action_shape
                pad_actions = np.zeros(pad_shape, dtype=actions.dtype)
                actions_chunk = np.concatenate([actions_chunk, pad_actions], axis=0)

        num_frames_per_view = actions_chunk.shape[0] + 1  # chunk_size + 1

        # Build per-view video tensors and concatenate along T dimension
        view_tensors = []
        for v in range(n_views):
            # pyrefly: ignore  # implicit-import
            img_tensor = torchvision.transforms.functional.to_tensor(current_frames[v]).unsqueeze(0)  # [1, C, H, W]
            vid_view = torch.cat(
                [img_tensor, torch.zeros_like(img_tensor).repeat(num_frames_per_view - 1, 1, 1, 1)], dim=0
            )  # [T, C, H, W]
            view_tensors.append(vid_view)

        # Concatenate views: [V*T, C, H, W]
        vid_input = torch.cat(view_tensors, dim=0)
        vid_input = (vid_input * 255.0).to(torch.uint8)
        vid_input = vid_input.unsqueeze(0).permute(0, 2, 1, 3, 4)  # [B, C, V*T, H, W]

        # Build view_indices: [0,0,...(T), 1,1,...(T), ...]
        view_indices = torch.cat([
            torch.full((num_frames_per_view,), v, dtype=torch.int64) for v in range(n_views)
        ])  # [V*T]

        # Resolve text_conditioned_views from the text mode setting
        text_conditioned_views = _MULTIVIEW_TEXT_MODE_MAP.get(
            inference_args.rlds_multiview_text_mode, []
        )

        # Generate with multiview parameters
        video = video2world_cli.generate_vid2world(
            prompt=inference_args.prompt or "",
            input_path=vid_input,
            action=torch.from_numpy(actions_chunk).float(),
            guidance=inference_args.guidance,
            num_video_frames=num_frames_per_view * n_views,
            num_latent_conditional_frames=inference_args.num_latent_conditional_frames,
            resolution=inference_args.resolution,
            seed=i,
            negative_prompt=inference_args.negative_prompt,
            view_indices=view_indices,
            sample_n_views=n_views,
            num_video_frames_per_view=num_frames_per_view,
            text_conditioned_views=text_conditioned_views,
        )

        # Output: [B=1, C, V*T, H, W] float [-1, 1]
        video_normalized = (video - (-1)) / (1 - (-1))
        video_uint8 = (torch.clamp(video_normalized[0], 0, 1) * 255).to(torch.uint8)  # [C, V*T, H, W]
        video_uint8 = video_uint8.permute(1, 2, 3, 0).cpu().numpy()  # [V*T, H, W, C]

        # Split back into per-view videos
        for v in range(n_views):
            start_t = v * num_frames_per_view
            end_t = start_t + num_frames_per_view
            view_video = video_uint8[start_t:end_t]  # [T, H, W, C]
            chunk_videos_per_view[v].append(view_video)
            # Update current frame for next chunk
            current_frames[v] = view_video[-1]

        if inference_args.single_chunk:
            break

    # Concatenate chunks per view and save
    result = []
    for v in range(n_views):
        chunks = chunk_videos_per_view[v]
        chunk_list = [chunks[0]] + [
            chunks[j][: inference_args.chunk_size] for j in range(1, len(chunks))
        ]
        concat_video = np.concatenate(chunk_list, axis=0)
        result.append(concat_video)

        if rank0:
            name = chunk_video_names[v]
            mediapy.write_video(name, concat_video, fps=inference_args.save_fps)
            logger.info(f"Saved multiview video to {name}")

    return result


def _run_rlds_multiview_inference(
    video2world_cli: Video2WorldInference,
    inference_args: ActionConditionedInferenceArguments,
    rank0: bool,
) -> list[dict]:
    """Run multiview inference using RLDS format data with multiple cameras.

    Discovers episodes by scanning {input_root}/data/ for parquet files,
    loads actions from parquet and initial frames from matching video files
    for all specified cameras. Generates multiview videos and evaluates
    per-view metrics if requested.

    Returns:
        List of per-episode evaluation metric dicts (empty if evaluate=False).
    """
    import pyarrow.parquet as pq
    from decord import VideoReader, cpu

    all_metrics = []

    input_root = str(inference_args.input_root)
    camera_keys = inference_args.rlds_camera_keys
    episodes = _discover_rlds_multiview_episodes(input_root, camera_keys)

    # Apply episode range filter
    start = inference_args.rlds_episode_start if inference_args.rlds_episode_start is not None else 0
    end = inference_args.rlds_episode_end if inference_args.rlds_episode_end is not None else len(episodes)
    selected_episodes = episodes[start:end]

    logger.info(
        f"RLDS multiview inference: {len(selected_episodes)} episodes "
        f"(index [{start}:{end}) of {len(episodes)} total), {len(camera_keys)} views"
    )

    # Action scaling
    if inference_args.rlds_action_scale is not None:
        action_scaler = np.array(inference_args.rlds_action_scale, dtype=np.float32)
    else:
        action_scaler = None

    for episode in selected_episodes:
        episode_name = episode["episode_name"]
        parquet_path = episode["parquet_path"]
        video_paths = episode["video_paths"]

        # Load actions from parquet (shared across views)
        table = pq.read_table(parquet_path)
        action_column = table[inference_args.rlds_action_key].to_pylist()
        n_frames = len(action_column)

        # Build frame indices matching training convention
        frame_ids = list(range(
            inference_args.start_frame_idx,
            n_frames,
            inference_args.fps_downsample_ratio,
        ))

        if len(frame_ids) < 2:
            logger.warning(f"{episode_name}: too few frames ({len(frame_ids)}), skipping")
            continue

        # Extract actions: actions[i] = action_column[frame_ids[i+1]]
        actions = np.array(
            [action_column[frame_ids[i + 1]] for i in range(len(frame_ids) - 1)],
            dtype=np.float32,
        )

        if action_scaler is not None:
            actions = actions * action_scaler

        # Load initial frames for all cameras
        img_arrays = []
        video_readers = {}
        for cam_key in camera_keys:
            vr = VideoReader(video_paths[cam_key], ctx=cpu(0), num_threads=2)
            video_readers[cam_key] = vr
            img = vr[inference_args.start_frame_idx].asnumpy()  # (H, W, C) uint8

            if inference_args.resolution != "none":
                try:
                    h, w = map(int, inference_args.resolution.split(","))
                    img = mediapy.resize_image(img, (h, w))
                except Exception as e:
                    logger.warning(f"Failed to resize image: {e}")

            img_arrays.append(img)

        gen_videos = _generate_multiview_video_from_actions(
            video2world_cli, actions, img_arrays, inference_args, episode_name, rank0
        )

        # Evaluate per-view if requested
        if inference_args.evaluate and gen_videos is not None and rank0:
            per_view_metrics = {}
            for v, cam_key in enumerate(camera_keys):
                vr = video_readers[cam_key]
                gt_frame_list = [vr[fid].asnumpy() for fid in frame_ids]
                gt_frames = np.stack(gt_frame_list, axis=0)

                if inference_args.resolution != "none":
                    try:
                        h, w = map(int, inference_args.resolution.split(","))
                        gt_frames = np.stack(
                            [mediapy.resize_image(f, (h, w)) for f in gt_frames]
                        )
                    except Exception as e:
                        logger.warning(f"Failed to resize GT frames: {e}")

                view_name = f"{episode_name}_view{v}_{cam_key}"
                metrics = _evaluate_video(gt_frames, gen_videos[v], video2world_cli, view_name)
                # Store aligned video pairs for dataset-level metrics
                num_aligned = min(len(gt_frames), len(gen_videos[v]))
                metrics["_gt_video"] = gt_frames[:num_aligned]
                metrics["_gen_video"] = gen_videos[v][:num_aligned]
                per_view_metrics[cam_key] = metrics

            all_metrics.append({
                "episode_name": episode_name,
                "per_view": per_view_metrics,
            })

    return all_metrics


def _compute_dataset_metrics(all_metrics: list[dict]) -> dict:
    """Compute dataset-level FID and FVD from collected video pairs.

    Extracts and removes the temporary ``_gt_video`` / ``_gen_video`` arrays
    from each per-video metrics dict, then computes FID and FVD over the
    full collection.  GPU OOM falls back to CPU automatically.

    Returns:
        dict with keys ``fid`` and ``fvd`` (float, NaN on failure).
    """
    gt_videos = [m.pop("_gt_video") for m in all_metrics if "_gt_video" in m]
    gen_videos = [m.pop("_gen_video") for m in all_metrics if "_gen_video" in m]

    results: dict[str, float] = {"fid": float("nan"), "fvd": float("nan")}

    if not gt_videos or not gen_videos:
        logger.warning(
            f"FID/FVD skipped: no video pairs collected "
            f"(gt={len(gt_videos)}, gen={len(gen_videos)}). "
            f"Ensure _gt_video/_gen_video are stored in per-video metrics."
        )
        return results

    try:
        from cosmos_predict2.evaluation_metrics import compute_fid, compute_fvd
    except ImportError as e:
        logger.warning(f"Cannot import evaluation_metrics (missing dependency?): {e}")
        return results

    for metric_name, compute_fn in [("fid", compute_fid), ("fvd", compute_fvd)]:
        try:
            results[metric_name] = compute_fn(gt_videos, gen_videos, device="cuda")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                logger.warning(f"GPU OOM for {metric_name}, retrying on CPU")
                try:
                    results[metric_name] = compute_fn(gt_videos, gen_videos, device="cpu")
                except Exception as e2:
                    logger.warning(f"{metric_name} computation failed on CPU: {e2}")
            else:
                logger.warning(f"{metric_name} computation failed: {e}")
        except Exception as e:
            logger.warning(f"{metric_name} computation failed: {e}")

    # Free collected video arrays
    del gt_videos, gen_videos

    return results


def _save_multiview_eval_results(
    all_metrics: list[dict],
    inference_args: ActionConditionedInferenceArguments,
) -> None:
    """Compute and save evaluation results for multiview inference.

    Aggregates per-view metrics across episodes, computes dataset-level FID/FVD
    per view, and writes a combined eval_metrics.json.
    """
    camera_keys = inference_args.rlds_camera_keys

    # Collect per-view metrics across all episodes for dataset-level computation
    per_view_all_metrics: dict[str, list[dict]] = {cam: [] for cam in camera_keys}
    for episode_metrics in all_metrics:
        for cam_key, view_metrics in episode_metrics["per_view"].items():
            per_view_all_metrics[cam_key].append(view_metrics)

    # Compute dataset-level metrics (FID/FVD) per view
    per_view_dataset_metrics = {}
    for cam_key in camera_keys:
        per_view_dataset_metrics[cam_key] = _compute_dataset_metrics(per_view_all_metrics[cam_key])

    # Build per-view summaries
    per_view_summary = {}
    for cam_key in camera_keys:
        vm = per_view_all_metrics[cam_key]
        per_view_summary[cam_key] = {
            "num_videos": len(vm),
            "psnr_mean": float(np.mean([m["psnr_mean"] for m in vm])),
            "ssim_mean": float(np.mean([m["ssim_mean"] for m in vm])),
            "latent_l2_mean": float(np.mean([m["latent_l2"] for m in vm])),
            "fid": per_view_dataset_metrics[cam_key]["fid"],
            "fvd": per_view_dataset_metrics[cam_key]["fvd"],
        }

    # Overall summary averaging across views
    summary = {
        "num_episodes": len(all_metrics),
        "num_views": len(camera_keys),
        "psnr_mean": float(np.mean([s["psnr_mean"] for s in per_view_summary.values()])),
        "ssim_mean": float(np.mean([s["ssim_mean"] for s in per_view_summary.values()])),
        "latent_l2_mean": float(np.mean([s["latent_l2_mean"] for s in per_view_summary.values()])),
        "per_view": per_view_summary,
    }

    # Serialize per-episode metrics (remove numpy arrays)
    serializable_episodes = []
    for episode_metrics in all_metrics:
        ep = {"episode_name": episode_metrics["episode_name"], "per_view": {}}
        for cam_key, vm in episode_metrics["per_view"].items():
            ep["per_view"][cam_key] = {k: v for k, v in vm.items() if not k.startswith("_")}
        serializable_episodes.append(ep)

    eval_results = {"per_episode": serializable_episodes, "summary": summary}

    eval_path = str(inference_args.save_root / "eval_metrics.json")
    with open(eval_path, "w") as f:
        json.dump(eval_results, f, indent=2)
    logger.info(f"Evaluation results saved to {eval_path}")

    for cam_key, vs in per_view_summary.items():
        logger.info(
            f"[Eval Summary] {cam_key}: "
            f"PSNR={vs['psnr_mean']:.2f}, "
            f"SSIM={vs['ssim_mean']:.4f}, "
            f"Latent_L2={vs['latent_l2_mean']:.4f}, "
            f"FID={vs['fid']:.4f}, "
            f"FVD={vs['fvd']:.4f}"
        )


def inference(
    setup_args: ActionConditionedSetupArguments,
    inference_args: ActionConditionedInferenceArguments,
):
    """Run action-conditioned video generation inference using resolved setup and per-run arguments."""
    torch.enable_grad(False)  # Disable gradient calculations for inference

    # Validate num_latent_conditional_frames at the very beginning
    if inference_args.num_latent_conditional_frames not in [0, 1, 2]:
        raise ValueError(
            f"num_latent_conditional_frames must be 0, 1 or 2, but got {inference_args.num_latent_conditional_frames}"
        )

    # Determine supported extensions based on num_latent_conditional_frames
    if inference_args.num_latent_conditional_frames > 1:
        # Check if input folder contains any videos
        has_videos = False
        for file_name in os.listdir(inference_args.input_root):
            file_ext = os.path.splitext(file_name)[1].lower()
            if file_ext in VIDEO_EXTENSIONS:
                has_videos = True
                break

        if not has_videos:
            raise ValueError(
                f"num_latent_conditional_frames={inference_args.num_latent_conditional_frames} > 1 requires video inputs, "
                f"but no videos found in {inference_args.input_root}. Found extensions: "
                f"{set(os.path.splitext(f)[1].lower() for f in os.listdir(inference_args.input_root) if os.path.splitext(f)[1])}"
            )

        logger.info(f"Using video-only mode with {inference_args.num_latent_conditional_frames} conditional frames")
    elif inference_args.num_latent_conditional_frames == 1:
        logger.info(f"Using image+video mode with {inference_args.num_latent_conditional_frames} conditional frame")

    # Get checkpoint and experiment from setup args
    checkpoint = MODEL_CHECKPOINTS[setup_args.model_key]
    experiment = setup_args.experiment or checkpoint.experiment
    # pyrefly: ignore  # missing-attribute
    checkpoint_path = setup_args.checkpoint_path or checkpoint.s3.uri

    # Ensure experiment is not None
    if experiment is None:
        raise ValueError("Experiment name must be provided either in setup args or checkpoint metadata")

    # Initialize the inference handler with context parallel support
    video2world_cli = Video2WorldInference(
        experiment_name=experiment,
        ckpt_path=checkpoint_path,
        s3_credential_path="",
        # pyrefly: ignore  # bad-argument-type
        context_parallel_size=setup_args.context_parallel_size,
        config_file=setup_args.config_file,
    )

    mem_bytes = torch.cuda.memory_allocated(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"GPU memory usage after model load: {mem_bytes / (1024**3):.2f} GB")

    # Only process files on rank 0 if using distributed processing
    rank0 = True
    # pyrefly: ignore  # unsupported-operation
    if setup_args.context_parallel_size > 1:
        rank0 = distributed.get_rank() == 0

    # Ensure save directory exists
    inference_args.save_root.mkdir(parents=True, exist_ok=True)

    # Dispatch based on data format
    if inference_args.data_format == "bridge":
        all_metrics = _run_bridge_inference(video2world_cli, inference_args, rank0)
    elif inference_args.data_format == "rlds":
        all_metrics = _run_rlds_inference(video2world_cli, inference_args, rank0)
    elif inference_args.data_format == "rlds_multiview":
        all_metrics = _run_rlds_multiview_inference(video2world_cli, inference_args, rank0)
    else:
        raise ValueError(f"Unknown data_format: {inference_args.data_format}")

    # Free inference model from GPU before FID/FVD computation
    del video2world_cli.model
    torch.cuda.empty_cache()

    # Save evaluation results
    if inference_args.evaluate and all_metrics and rank0:
        if inference_args.data_format == "rlds_multiview":
            _save_multiview_eval_results(all_metrics, inference_args)
        else:
            # Compute dataset-level metrics (FID, FVD) — also pops _gt_video/_gen_video
            dataset_metrics = _compute_dataset_metrics(all_metrics)

            summary = {
                "num_videos": len(all_metrics),
                "psnr_mean": float(np.mean([m["psnr_mean"] for m in all_metrics])),
                "ssim_mean": float(np.mean([m["ssim_mean"] for m in all_metrics])),
                "latent_l2_mean": float(np.mean([m["latent_l2"] for m in all_metrics])),
                "fid": dataset_metrics["fid"],
                "fvd": dataset_metrics["fvd"],
            }
            eval_results = {"per_video": all_metrics, "summary": summary}

            eval_path = str(inference_args.save_root / "eval_metrics.json")
            with open(eval_path, "w") as f:
                json.dump(eval_results, f, indent=2)
            logger.info(f"Evaluation results saved to {eval_path}")
            logger.info(
                f"[Eval Summary] {summary['num_videos']} videos: "
                f"PSNR={summary['psnr_mean']:.2f}, "
                f"SSIM={summary['ssim_mean']:.4f}, "
                f"Latent_L2={summary['latent_l2_mean']:.4f}, "
                f"FID={summary['fid']:.4f}, "
                f"FVD={summary['fvd']:.4f}"
            )

    # Synchronize all processes before cleanup
    # pyrefly: ignore  # unsupported-operation
    if setup_args.context_parallel_size > 1:
        torch.distributed.barrier()

    # Clean up distributed resources
    video2world_cli.cleanup()
