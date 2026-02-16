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
FID (Fréchet Inception Distance) and FVD (Fréchet Video Distance) metrics
for evaluating generated video quality.

FID measures similarity between two sets of images using InceptionV3 features
(2048-dim pool layer). All frames from all videos are pooled together.
Reference: https://github.com/mseitzer/pytorch-fid

FVD measures similarity between two sets of videos using 3D CNN features.
Each video is one sample. We use torchvision's R3D-18 (Kinetics-400) as the
feature backbone.  Note that canonical FVD uses an I3D model; absolute values
from R3D-18 are not directly comparable to I3D-based FVD, but relative
comparisons within this pipeline remain valid.
Reference: https://github.com/universome/stylegan-v
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


# ---------------------------------------------------------------------------
# Fréchet Distance (shared by FID and FVD)
# ---------------------------------------------------------------------------


def _estimate_covariance(features: np.ndarray) -> np.ndarray:
    """Estimate covariance with Ledoit-Wolf shrinkage when N < D.

    When the number of samples is smaller than the feature dimension the sample
    covariance is rank-deficient, causing the Fréchet distance to be severely
    underestimated.  Ledoit-Wolf shrinkage regularises the estimate toward a
    scaled identity matrix, yielding a full-rank covariance even in the
    low-sample regime.

    Falls back to ``np.cov`` when sklearn is unavailable or when N >= D (where
    the sample covariance is already full-rank).
    """
    n, d = features.shape
    if n >= d:
        return np.cov(features, rowvar=False)
    try:
        from sklearn.covariance import LedoitWolf

        return LedoitWolf().fit(features).covariance_
    except ImportError:
        logger.warning(
            "sklearn not available; falling back to np.cov. "
            "Install scikit-learn for Ledoit-Wolf shrinkage (recommended when N < D)."
        )
        return np.cov(features, rowvar=False)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Calculate the Fréchet Distance between two multivariate Gaussians.

    d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2 * sqrt(C_1 @ C_2))

    Args:
        mu1: Mean of the first Gaussian, shape (D,).
        sigma1: Covariance matrix of the first Gaussian, shape (D, D).
        mu2: Mean of the second Gaussian, shape (D,).
        sigma2: Covariance matrix of the second Gaussian, shape (D, D).
        eps: Small constant for numerical stability when the product is singular.

    Returns:
        The Fréchet distance (float).
    """
    from scipy import linalg

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, f"Mean shape mismatch: {mu1.shape} vs {mu2.shape}"
    assert sigma1.shape == sigma2.shape, f"Covariance shape mismatch: {sigma1.shape} vs {sigma2.shape}"

    diff = mu1 - mu2

    # Compute sqrt(sigma1 @ sigma2)
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        logger.warning(
            "Fréchet distance: singular product of covariances, "
            "adding eps to diagonal for numerical stability"
        )
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))

    # Numerical error might give a slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component in sqrtm result: {m}")
        covmean = covmean.real

    return float(
        diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    )


# ---------------------------------------------------------------------------
# FID (Fréchet Inception Distance)
# ---------------------------------------------------------------------------


def _build_inception_feature_extractor(device):
    """Build an InceptionV3 model that returns 2048-dim pool features.

    Uses torchvision's ImageNet-pretrained InceptionV3 with the final FC layer
    replaced by an identity mapping so the output is the 2048-dim average-pool
    feature vector.
    """
    from torchvision.models import Inception_V3_Weights, inception_v3

    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()  # 2048-dim pool features instead of class logits
    model.eval()
    return model.to(device)


@torch.no_grad()
def _extract_inception_features(images, model, device, batch_size=64):
    """Extract 2048-dim InceptionV3 features from a set of images.

    Args:
        images: numpy array (N, H, W, 3) uint8.
        model: InceptionV3 feature extractor (fc = Identity).
        device: torch device.
        batch_size: Images per forward pass.

    Returns:
        numpy array (N, 2048).
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    all_features = []
    for start in range(0, len(images), batch_size):
        batch_np = images[start : start + batch_size]
        # (B, H, W, 3) uint8 → (B, 3, H, W) float [0, 1]
        x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().to(device) / 255.0
        # Resize to 299×299 (InceptionV3 input size)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        # ImageNet normalisation
        x = (x - mean) / std

        features = model(x)  # (B, 2048)
        all_features.append(features.cpu().numpy())

    return np.concatenate(all_features, axis=0)


def compute_fid(gt_videos, gen_videos, device="cuda", batch_size=64):
    """Compute FID between ground-truth and generated video frames.

    All frames from every video are pooled into one image set per side.
    InceptionV3 features (2048-dim) are extracted and the Fréchet distance
    is computed between the two feature distributions.

    Args:
        gt_videos:  list of numpy arrays, each (T_i, H, W, 3) uint8.
        gen_videos: list of numpy arrays, each (T_i, H, W, 3) uint8.
        device: Torch device string (e.g. "cuda" or "cpu").
        batch_size: Batch size for InceptionV3 inference.

    Returns:
        FID score (float, lower is better).  Returns NaN if computation
        is not possible (too few samples, missing dependencies, etc.).
    """
    # Pool all frames from all videos
    gt_frames = np.concatenate(gt_videos, axis=0)
    gen_frames = np.concatenate(gen_videos, axis=0)

    if len(gt_frames) < 2 or len(gen_frames) < 2:
        logger.warning(
            f"FID requires at least 2 frames per set, "
            f"got gt={len(gt_frames)}, gen={len(gen_frames)}. Skipping."
        )
        return float("nan")

    logger.info(
        f"Computing FID: {len(gt_frames)} GT frames, {len(gen_frames)} generated frames"
    )

    model = _build_inception_feature_extractor(device)
    try:
        gt_feats = _extract_inception_features(gt_frames, model, device, batch_size)
        gen_feats = _extract_inception_features(gen_frames, model, device, batch_size)
    finally:
        del model
        torch.cuda.empty_cache()

    mu_gt = np.mean(gt_feats, axis=0)
    sigma_gt = _estimate_covariance(gt_feats)
    mu_gen = np.mean(gen_feats, axis=0)
    sigma_gen = _estimate_covariance(gen_feats)

    fid = calculate_frechet_distance(mu_gt, sigma_gt, mu_gen, sigma_gen)
    logger.info(f"FID = {fid:.4f}")
    return fid


# ---------------------------------------------------------------------------
# FVD (Fréchet Video Distance)
# ---------------------------------------------------------------------------


def _build_video_feature_extractor(device):
    """Build an R3D-18 model that returns 512-dim video features.

    Uses torchvision's R3D-18 pretrained on Kinetics-400 with the final FC
    layer replaced by an identity mapping.
    """
    from torchvision.models.video import R3D_18_Weights, r3d_18

    model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    model.fc = nn.Identity()  # 512-dim features instead of class logits
    model.eval()
    return model.to(device)


def _preprocess_video_clip(video, num_frames, spatial_size, device):
    """Resample and normalise a single video clip for R3D-18.

    Args:
        video: numpy array (T, H, W, 3) uint8.
        num_frames: Target temporal length (e.g. 16).
        spatial_size: Target spatial resolution (e.g. 112).
        device: torch device.

    Returns:
        Tensor (1, 3, num_frames, spatial_size, spatial_size).
    """
    T = video.shape[0]

    # Temporal resampling: uniformly sample num_frames
    if T >= num_frames:
        indices = np.linspace(0, T - 1, num_frames, dtype=int)
        video = video[indices]
    else:
        # Pad by repeating the last frame
        pad = np.repeat(video[-1:], num_frames - T, axis=0)
        video = np.concatenate([video, pad], axis=0)

    # (num_frames, H, W, 3) → (num_frames, 3, H, W) float [0, 1]
    x = torch.from_numpy(video).permute(0, 3, 1, 2).float() / 255.0

    # Spatial resize
    x = F.interpolate(
        x, size=(spatial_size, spatial_size), mode="bilinear", align_corners=False
    )

    # Kinetics-400 normalisation
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1)
    x = (x - mean) / std

    # (num_frames, 3, H, W) → (1, 3, num_frames, H, W)
    x = x.permute(1, 0, 2, 3).unsqueeze(0)
    return x.to(device)


@torch.no_grad()
def _extract_video_features(
    videos, model, device, batch_size=4, num_frames=16, spatial_size=112
):
    """Extract video-level features from a list of clips.

    Args:
        videos: list of numpy arrays, each (T_i, H, W, 3) uint8.
        model: R3D-18 feature extractor (fc = Identity).
        device: torch device.
        batch_size: Videos per forward pass.
        num_frames: Temporal resampling target.
        spatial_size: Spatial resolution target.

    Returns:
        numpy array (len(videos), 512).
    """
    all_features = []
    for start in range(0, len(videos), batch_size):
        batch_videos = videos[start : start + batch_size]
        tensors = [
            _preprocess_video_clip(v, num_frames, spatial_size, device)
            for v in batch_videos
        ]
        batch = torch.cat(tensors, dim=0)  # (B, 3, T, H, W)
        features = model(batch)  # (B, 512)
        all_features.append(features.cpu().numpy())

    return np.concatenate(all_features, axis=0)


def compute_fvd(gt_videos, gen_videos, device="cuda", batch_size=4, num_frames=16):
    """Compute FVD between ground-truth and generated videos.

    Each video clip is treated as one sample.  Features are extracted with
    R3D-18 (Kinetics-400, 512-dim) and the Fréchet distance is computed.

    Args:
        gt_videos:  list of numpy arrays, each (T_i, H, W, 3) uint8.
        gen_videos: list of numpy arrays, each (T_i, H, W, 3) uint8.
        device: Torch device string (e.g. "cuda" or "cpu").
        batch_size: Batch size for video feature extraction.
        num_frames: Number of frames to uniformly sample from each video.

    Returns:
        FVD score (float, lower is better).  Returns NaN if computation
        is not possible.
    """
    if len(gt_videos) < 2 or len(gen_videos) < 2:
        logger.warning(
            f"FVD requires at least 2 videos per set, "
            f"got gt={len(gt_videos)}, gen={len(gen_videos)}. Skipping."
        )
        return float("nan")

    logger.info(
        f"Computing FVD: {len(gt_videos)} GT videos, {len(gen_videos)} generated videos"
    )

    model = _build_video_feature_extractor(device)
    try:
        gt_feats = _extract_video_features(
            gt_videos, model, device, batch_size, num_frames
        )
        gen_feats = _extract_video_features(
            gen_videos, model, device, batch_size, num_frames
        )
    finally:
        del model
        torch.cuda.empty_cache()

    mu_gt = np.mean(gt_feats, axis=0)
    sigma_gt = _estimate_covariance(gt_feats)
    mu_gen = np.mean(gen_feats, axis=0)
    sigma_gen = _estimate_covariance(gen_feats)

    fvd = calculate_frechet_distance(mu_gt, sigma_gt, mu_gen, sigma_gen)
    logger.info(f"FVD = {fvd:.4f}")
    return fvd
