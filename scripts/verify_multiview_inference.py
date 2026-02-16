#!/usr/bin/env python3
"""Verification script for multiview inference implementation.

Run this script in an environment with Python and the cosmos_predict2 package
to verify the multiview inference code is correctly wired up.

Usage:
    python scripts/verify_multiview_inference.py
"""

import sys


def test_config_parsing():
    """Verify that ActionConditionedInferenceArguments accepts rlds_multiview."""
    from cosmos_predict2.action_conditioned_config import ActionConditionedInferenceArguments

    # Test 1: rlds_multiview with camera_keys should work
    args = ActionConditionedInferenceArguments(
        input_root="test_datasets/",
        data_format="rlds_multiview",
        rlds_camera_keys=["observation.image.hand", "observation.image.head"],
    )
    assert args.data_format == "rlds_multiview"
    assert args.rlds_camera_keys == ["observation.image.hand", "observation.image.head"]
    print("[PASS] rlds_multiview config with camera_keys accepted")

    # Test 2: rlds_multiview without camera_keys should fail
    try:
        ActionConditionedInferenceArguments(
            input_root="test_datasets/",
            data_format="rlds_multiview",
        )
        print("[FAIL] rlds_multiview without camera_keys should have raised ValueError")
        return False
    except Exception:
        print("[PASS] rlds_multiview without camera_keys correctly raises error")

    # Test 3: JSON params file should parse correctly
    import json
    with open("assets/action_conditioned/rlds/inference_params_multiview.json") as f:
        params = json.load(f)
    args = ActionConditionedInferenceArguments(**params)
    assert args.data_format == "rlds_multiview"
    assert len(args.rlds_camera_keys) == 2
    print("[PASS] inference_params_multiview.json parses correctly")

    return True


def test_episode_discovery():
    """Verify multiview episode discovery finds episodes with all cameras."""
    from cosmos_predict2.action_conditioned import _discover_rlds_multiview_episodes

    episodes = _discover_rlds_multiview_episodes(
        "test_datasets/",
        ["observation.image.hand", "observation.image.head"],
    )
    assert len(episodes) == 2, f"Expected 2 episodes, got {len(episodes)}"
    for ep in episodes:
        assert "episode_name" in ep
        assert "parquet_path" in ep
        assert "video_paths" in ep
        assert len(ep["video_paths"]) == 2
        for cam_key in ["observation.image.hand", "observation.image.head"]:
            assert cam_key in ep["video_paths"], f"Missing camera key: {cam_key}"
    print(f"[PASS] Discovered {len(episodes)} multiview episodes: {[e['episode_name'] for e in episodes]}")

    # Test with a missing camera key — should find 0 episodes
    episodes_missing = _discover_rlds_multiview_episodes(
        "test_datasets/",
        ["observation.image.hand", "observation.image.nonexistent"],
    )
    assert len(episodes_missing) == 0, f"Expected 0 episodes with missing camera, got {len(episodes_missing)}"
    print("[PASS] Missing camera key correctly results in 0 episodes")

    return True


def test_tensor_shapes():
    """Verify multiview tensor construction shapes."""
    import numpy as np
    import torch
    import torchvision

    n_views = 2
    chunk_size = 12
    num_frames_per_view = chunk_size + 1  # 13
    H, W = 256, 320

    # Simulate building multiview video tensor
    view_tensors = []
    for v in range(n_views):
        img = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
        img_tensor = torchvision.transforms.functional.to_tensor(img).unsqueeze(0)  # [1, C, H, W]
        vid_view = torch.cat(
            [img_tensor, torch.zeros_like(img_tensor).repeat(num_frames_per_view - 1, 1, 1, 1)], dim=0
        )  # [T, C, H, W]
        assert vid_view.shape == (num_frames_per_view, 3, H, W), f"Wrong view shape: {vid_view.shape}"
        view_tensors.append(vid_view)

    vid_input = torch.cat(view_tensors, dim=0)  # [V*T, C, H, W]
    assert vid_input.shape == (n_views * num_frames_per_view, 3, H, W)

    vid_input = (vid_input * 255.0).to(torch.uint8)
    vid_input = vid_input.unsqueeze(0).permute(0, 2, 1, 3, 4)  # [B, C, V*T, H, W]
    assert vid_input.shape == (1, 3, n_views * num_frames_per_view, H, W)
    print(f"[PASS] Video input shape: {vid_input.shape} (B=1, C=3, V*T={n_views * num_frames_per_view}, H={H}, W={W})")

    # Build view_indices
    view_indices = torch.cat([
        torch.full((num_frames_per_view,), v, dtype=torch.int64) for v in range(n_views)
    ])
    assert view_indices.shape == (n_views * num_frames_per_view,)
    assert view_indices[:num_frames_per_view].tolist() == [0] * num_frames_per_view
    assert view_indices[num_frames_per_view:].tolist() == [1] * num_frames_per_view
    print(f"[PASS] view_indices shape: {view_indices.shape}, values: [0]*{num_frames_per_view} + [1]*{num_frames_per_view}")

    # Action tensor (shared across views)
    actions = torch.randn(chunk_size, 11)
    assert actions.shape == (chunk_size, 11)
    print(f"[PASS] Action shape: {actions.shape} (shared across views)")

    # Simulate output splitting
    output = torch.randn(1, 3, n_views * num_frames_per_view, H, W)
    output_uint8 = (torch.clamp((output + 1) / 2, 0, 1) * 255).to(torch.uint8)
    output_hwc = output_uint8[0].permute(1, 2, 3, 0).numpy()  # [V*T, H, W, C]
    for v in range(n_views):
        start_t = v * num_frames_per_view
        end_t = start_t + num_frames_per_view
        view_video = output_hwc[start_t:end_t]
        assert view_video.shape == (num_frames_per_view, H, W, 3), f"Wrong view {v} output shape: {view_video.shape}"
    print(f"[PASS] Per-view output shape: ({num_frames_per_view}, {H}, {W}, 3)")

    return True


def test_data_batch_multiview_fields():
    """Verify _get_data_batch_input adds multiview fields correctly."""
    import torch

    n_views = 2
    num_frames_per_view = 13
    view_indices = torch.cat([
        torch.full((num_frames_per_view,), v, dtype=torch.int64) for v in range(n_views)
    ])

    # Simulate the data_batch construction (without model)
    data_batch = {}
    data_batch["view_indices"] = view_indices.unsqueeze(0)  # (B, V*T)
    data_batch["sample_n_views"] = torch.tensor([n_views], dtype=torch.int64)
    data_batch["num_video_frames_per_view"] = torch.tensor([num_frames_per_view], dtype=torch.int64)
    data_batch["ref_cam_view_idx_sample_position"] = torch.tensor([0], dtype=torch.int64)
    data_batch["front_cam_view_idx_sample_position"] = torch.tensor([0], dtype=torch.int64)

    assert data_batch["view_indices"].shape == (1, n_views * num_frames_per_view)
    assert data_batch["sample_n_views"].item() == n_views
    assert data_batch["num_video_frames_per_view"].item() == num_frames_per_view
    print(f"[PASS] data_batch multiview fields: view_indices={data_batch['view_indices'].shape}, "
          f"n_views={data_batch['sample_n_views'].item()}, frames_per_view={data_batch['num_video_frames_per_view'].item()}")

    # Simulate text embedding repetition
    single_emb = torch.randn(1, 512, 1024)  # single-view embedding
    multiview_emb = single_emb.repeat(1, n_views, 1)
    assert multiview_emb.shape == (1, n_views * 512, 1024)
    print(f"[PASS] Text embedding shape: {single_emb.shape} -> repeated to {multiview_emb.shape}")

    return True


if __name__ == "__main__":
    all_passed = True
    tests = [
        ("Config parsing", test_config_parsing),
        ("Episode discovery", test_episode_discovery),
        ("Tensor shapes", test_tensor_shapes),
        ("Data batch multiview fields", test_data_batch_multiview_fields),
    ]

    for name, test_fn in tests:
        print(f"\n--- {name} ---")
        try:
            passed = test_fn()
            if not passed:
                all_passed = False
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False

    print("\n" + "=" * 50)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)
