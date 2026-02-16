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
Text-conditioned video generation inference from RLDS or Bridge data.

Generates video conditioned on a text prompt and the first frame of an episode,
using the base model (image2world-style conditioning) instead of action conditioning.
"""

import json
import os

import mediapy
import numpy as np
import torch
import torchvision
from loguru import logger

from cosmos_predict2._src.imaginaire.utils import distributed
from cosmos_predict2._src.predict2.inference.video2world import (
    Video2WorldInference,
    resize_input,
)
from cosmos_predict2.action_conditioned import (
    _compute_dataset_metrics,
    _discover_rlds_episodes,
    _evaluate_video,
)
from cosmos_predict2.config import MODEL_CHECKPOINTS
from cosmos_predict2.text_conditioned_config import (
    TextConditionedInferenceArguments,
    TextConditionedSetupArguments,
)


def _load_episode_tasks(input_root: str) -> dict[int, str]:
    """Load episode tasks from meta/episodes.jsonl.

    Reads the JSONL file and builds a mapping from episode_index to the
    tasks string (multiple tasks are joined with ". ").

    Args:
        input_root: Root path of the RLDS dataset.

    Returns:
        Dict mapping episode_index (int) to tasks prompt (str).
    """
    meta_path = os.path.join(input_root, "meta", "episodes.jsonl")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"Episode metadata not found: {meta_path}")

    episode_tasks: dict[int, str] = {}
    with open(meta_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            ep_index = entry["episode_index"]
            tasks = entry.get("tasks", [])
            episode_tasks[ep_index] = ". ".join(tasks)

    logger.info(f"Loaded tasks for {len(episode_tasks)} episodes from {meta_path}")
    return episode_tasks


def _episode_name_to_index(episode_name: str) -> int:
    """Extract episode index from episode name (e.g., 'episode_000000' -> 0)."""
    # episode_name is like "episode_000000"
    return int(episode_name.split("_")[-1])


def _generate_video_from_text(
    video2world_cli: Video2WorldInference,
    img_array: np.ndarray,
    prompt: str,
    inference_args: TextConditionedInferenceArguments,
    episode_name: str,
    rank0: bool,
) -> np.ndarray | None:
    """Generate a video from a text prompt and an initial frame.

    Args:
        video2world_cli: The initialized inference handler.
        img_array: Initial frame as numpy array (H, W, 3) uint8.
        prompt: Text prompt for this episode.
        inference_args: Inference arguments.
        episode_name: Name identifier for the output video file.
        rank0: Whether this is rank 0 (for saving output in distributed mode).

    Returns:
        Generated video as numpy array (T, H, W, C) uint8, or None if skipped.
    """
    video_name = str(inference_args.save_root / f"{episode_name}.mp4")
    logger.info(f"Saving video to {video_name}")

    if os.path.exists(video_name):
        logger.info(f"Video already exists: {video_name}")
        if inference_args.evaluate:
            return mediapy.read_video(video_name)
        return None

    logger.info(f"[{episode_name}] prompt: {prompt}")

    # Get the correct number of frames needed by the model
    model_required_frames = video2world_cli.model.tokenizer.get_pixel_num_frames(
        video2world_cli.model.config.state_t
    )

    # Resolve target resolution (match generate_vid2world string-path behavior)
    if inference_args.resolution == "none":
        video_resolution = list(video2world_cli.model.get_video_height_width())
    else:
        video_resolution = [int(x) for x in inference_args.resolution.split(",")]

    # Construct input video tensor: first frame + zeros
    # pyrefly: ignore  # implicit-import
    img_tensor = torchvision.transforms.functional.to_tensor(img_array).unsqueeze(0)  # (1, C, H, W)
    vid_input = torch.cat(
        [img_tensor, torch.zeros_like(img_tensor).repeat(model_required_frames - 1, 1, 1, 1)], dim=0
    )
    vid_input = (vid_input * 255.0).to(torch.uint8)
    # Aspect-preserving resize + center crop (same as read_and_process_image)
    vid_input = resize_input(vid_input, video_resolution)
    vid_input = vid_input.unsqueeze(0).permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)

    # Generate video with text prompt + first frame conditioning (no action)
    video = video2world_cli.generate_vid2world(
        prompt=prompt,
        input_path=vid_input,
        guidance=inference_args.guidance,
        num_video_frames=model_required_frames,
        num_latent_conditional_frames=inference_args.num_latent_conditional_frames,
        resolution=inference_args.resolution,
        seed=inference_args.seed,
        negative_prompt=inference_args.negative_prompt,
        num_steps=inference_args.num_steps,
    )

    # Trim to requested output frames
    num_output_frames = inference_args.num_output_frames
    video = video[:, :, :num_output_frames, :, :]

    # Convert from [-1, 1] to uint8 [0, 255]
    video_normalized = (video - (-1)) / (1 - (-1))
    video_clamped = (
        (torch.clamp(video_normalized[0], 0, 1) * 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    )

    if rank0:
        mediapy.write_video(video_name, video_clamped, fps=inference_args.save_fps)
        logger.info(f"Saved video to {video_name}")

    return video_clamped


def _run_rlds_text_inference(
    video2world_cli: Video2WorldInference,
    inference_args: TextConditionedInferenceArguments,
    rank0: bool,
) -> list[dict]:
    """Run text-conditioned inference using RLDS format data.

    Discovers episodes by scanning {input_root}/data/ for parquet files,
    loads initial frames from matching video files, and generates video
    conditioned on the text prompt (from meta/episodes.jsonl tasks) and first frame.

    Returns:
        List of per-video evaluation metric dicts (empty if evaluate=False).
    """
    from decord import VideoReader, cpu

    all_metrics = []

    input_root = str(inference_args.input_root)
    episodes = _discover_rlds_episodes(input_root, inference_args.rlds_camera_key)

    # Load per-episode tasks from meta/episodes.jsonl
    episode_tasks = _load_episode_tasks(input_root)

    # Apply episode range filter
    start = inference_args.rlds_episode_start if inference_args.rlds_episode_start is not None else 0
    end = inference_args.rlds_episode_end if inference_args.rlds_episode_end is not None else len(episodes)
    selected_episodes = episodes[start:end]

    logger.info(
        f"Text-conditioned inference: {len(selected_episodes)} episodes "
        f"(index [{start}:{end}) of {len(episodes)} total)"
    )

    for episode in selected_episodes:
        episode_name = episode["episode_name"]
        video_path = episode["video_path"]

        # Resolve prompt: per-episode tasks from meta/episodes.jsonl, fallback to config prompt
        ep_index = _episode_name_to_index(episode_name)
        if ep_index in episode_tasks:
            prompt = episode_tasks[ep_index]
        elif inference_args.prompt is not None:
            prompt = inference_args.prompt
        else:
            logger.warning(f"{episode_name}: no task found in episodes.jsonl and no fallback prompt, skipping")
            continue

        # Load initial frame from video
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
        img_array = vr[inference_args.start_frame_idx].asnumpy()  # (H, W, C) uint8

        gen_video = _generate_video_from_text(
            video2world_cli, img_array, prompt, inference_args, episode_name, rank0
        )

        # Evaluate if requested
        if inference_args.evaluate and gen_video is not None and rank0:
            # Extract GT frames at matching frame indices
            num_gen_frames = len(gen_video)
            frame_ids = list(range(
                inference_args.start_frame_idx,
                inference_args.start_frame_idx + num_gen_frames * inference_args.fps_downsample_ratio,
                inference_args.fps_downsample_ratio,
            ))
            # Clamp to available frames
            frame_ids = [fid for fid in frame_ids if fid < len(vr)]
            gt_frames = np.stack([vr[fid].asnumpy() for fid in frame_ids], axis=0)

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


def _run_bridge_text_inference(
    video2world_cli: Video2WorldInference,
    inference_args: TextConditionedInferenceArguments,
    rank0: bool,
) -> list[dict]:
    """Run text-conditioned inference using Bridge format data (JSON annotations + video files).

    Iterates over annotation JSON files in {input_root}/{input_json_sub_folder}/,
    loads initial frames from referenced videos, and generates video conditioned
    on the text prompt (from annotation JSON "texts" field) and first frame.

    Returns:
        List of per-video evaluation metric dicts (empty if evaluate=False).
    """
    from glob import glob

    all_metrics = []

    input_video_path = inference_args.input_root
    input_json_path = inference_args.input_root / inference_args.input_json_sub_folder
    input_json_list = sorted(glob(str(input_json_path / "*.json")))

    selected_jsons = input_json_list[inference_args.bridge_start : inference_args.bridge_end]

    logger.info(
        f"Bridge text-conditioned inference: {len(selected_jsons)} annotations "
        f"(index [{inference_args.bridge_start}:{inference_args.bridge_end}) "
        f"of {len(input_json_list)} total)"
    )

    for annotation_path in selected_jsons:
        with open(annotation_path, "r") as f:
            json_data = json.load(f)

        # Extract text prompt from annotation
        texts = json_data.get("texts", [])
        if texts:
            prompt = texts[0]
        elif inference_args.prompt is not None:
            prompt = inference_args.prompt
        else:
            logger.warning(
                f"{annotation_path}: no 'texts' found in annotation and no fallback prompt, skipping"
            )
            continue

        # Resolve video path from annotation
        camera_id = inference_args.camera_id
        video_entry = json_data["videos"][camera_id]
        if isinstance(video_entry, dict):
            video_path = str(input_video_path / video_entry["video_path"])
        else:
            video_path = str(input_video_path / video_entry)

        # Load video
        video_array = mediapy.read_video(video_path)
        img_array = video_array[inference_args.start_frame_idx]

        # Use annotation filename (without extension) as the episode name
        episode_name = os.path.splitext(os.path.basename(annotation_path))[0]

        gen_video = _generate_video_from_text(
            video2world_cli, img_array, prompt, inference_args, episode_name, rank0
        )

        # Evaluate if requested
        if inference_args.evaluate and gen_video is not None and rank0:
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

            metrics = _evaluate_video(gt_frames, gen_video, video2world_cli, episode_name)
            # Store aligned video pairs for dataset-level metrics (FID/FVD)
            num_aligned = min(len(gt_frames), len(gen_video))
            metrics["_gt_video"] = gt_frames[:num_aligned]
            metrics["_gen_video"] = gen_video[:num_aligned]
            all_metrics.append(metrics)

    return all_metrics


def inference(
    setup_args: TextConditionedSetupArguments,
    inference_args: TextConditionedInferenceArguments,
):
    """Run text-conditioned video generation inference using resolved setup and per-run arguments."""
    torch.enable_grad(False)

    # Validate num_latent_conditional_frames
    if inference_args.num_latent_conditional_frames not in [0, 1]:
        raise ValueError(
            f"num_latent_conditional_frames must be 0 or 1, but got {inference_args.num_latent_conditional_frames}"
        )

    # Get checkpoint and experiment from setup args
    checkpoint = MODEL_CHECKPOINTS[setup_args.model_key]
    experiment = setup_args.experiment or checkpoint.experiment

    if experiment is None:
        raise ValueError("Experiment name must be provided either in setup args or checkpoint metadata")

    # pyrefly: ignore  # missing-attribute
    checkpoint_path = setup_args.checkpoint_path or checkpoint.s3.uri

    # Initialize the inference handler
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
        all_metrics = _run_bridge_text_inference(video2world_cli, inference_args, rank0)
    elif inference_args.data_format == "rlds":
        all_metrics = _run_rlds_text_inference(video2world_cli, inference_args, rank0)
    else:
        raise ValueError(f"Unknown data_format: {inference_args.data_format}")

    # Free inference model from GPU before FID/FVD computation
    del video2world_cli.model
    torch.cuda.empty_cache()

    # Save evaluation results
    if inference_args.evaluate and all_metrics and rank0:
        # Compute dataset-level metrics (FID, FVD)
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
