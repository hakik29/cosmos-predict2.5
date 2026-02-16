# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from src.utils.logging import get_logger

logger = get_logger(__name__, force=True)


def euler2rotm(euler_angles):
    """
    Convert Euler angles (roll, pitch, yaw) to rotation matrix.

    Args:
        euler_angles: numpy array of shape (..., 3) containing [roll, pitch, yaw]

    Returns:
        Rotation matrix of shape (..., 3, 3)
    """
    if len(euler_angles.shape) == 1:
        return Rotation.from_euler('xyz', euler_angles, degrees=False).as_matrix()
    else:
        return np.array([Rotation.from_euler('xyz', angles, degrees=False).as_matrix()
                        for angles in euler_angles])


def l1(a, b):
    return torch.mean(torch.abs(a - b), dim=-1)


def round_small_elements(tensor, threshold):
    mask = torch.abs(tensor) < threshold
    new_tensor = tensor.clone()
    new_tensor[mask] = 0
    return new_tensor


def cem(
    context_frame,
    context_pose,
    goal_frame,
    world_model,
    rollout=1,
    cem_steps=100,
    momentum_mean=0.25,
    momentum_std=0.95,
    momentum_mean_gripper=0.15,
    momentum_std_gripper=0.15,
    samples=100,
    topk=10,
    verbose=False,
    maxnorm=0.05,
    axis={},
    objective=l1,
    close_gripper=None,
):
    """
    :param context_frame: [B=1, T=1, HW, D]
    :param goal_frame: [B=1, T=1, HW, D]
    :param world_model: f(context_frame, action) -> next_frame [B, 1, HW, D]
    :return: [B=1, rollout, 7] an action trajectory over rollout horizon

    Cross-Entropy Method
    -----------------------
    1. for rollout horizon:
    1.1. sample several actions
    1.2. compute next states using WM
    3. compute similarity of final states to goal_frames
    4. select topk samples and update mean and std using topk action trajs
    5. choose final action to be mean of distribution
    """
    context_frame = context_frame.repeat(samples, 1, 1, 1)  # Reshape to [S, 1, HW, D]
    goal_frame = goal_frame.repeat(samples, 1, 1, 1)  # Reshape to [S, 1, HW, D]
    context_pose = context_pose.repeat(samples, 1, 1)  # Reshape to [S, 1, 7]

    # Current estimate of the mean/std of distribution over action trajectories
    mean = torch.cat(
        [
            torch.zeros((rollout, 3), device=context_frame.device),
            torch.zeros((rollout, 1), device=context_frame.device),
        ],
        dim=-1,
    )

    std = torch.cat(
        [
            torch.ones((rollout, 3), device=context_frame.device) * maxnorm,
            torch.ones((rollout, 1), device=context_frame.device),
        ],
        dim=-1,
    )

    for ax in axis.keys():
        mean[:, ax] = axis[ax]

    def sample_action_traj():
        """
        Sample action trajectories and predict outcomes using Cosmos.

        Cosmos generates the entire rollout in one forward pass:
        - Input: initial frame + action sequence [rollout, 7]
        - Output: final frame after rollout steps
        """
        # Sample entire action trajectory at once [samples, rollout, 4]
        # where 4 = [dx, dy, dz, gripper] (rotation is set to zero)
        action_traj = torch.randn(samples, rollout, mean.size(1), device=mean.device)

        for h in range(rollout):
            action_traj[:, h] = action_traj[:, h] * std[h] + mean[h]
            action_traj[:, h, :3] = torch.clip(action_traj[:, h, :3], min=-maxnorm, max=maxnorm)
            action_traj[:, h, -1:] = torch.clip(action_traj[:, h, -1:], min=-0.75, max=0.75)

            for ax in axis.keys():
                action_traj[:, h, ax] = axis[ax]

            if close_gripper is not None and h >= close_gripper:
                action_traj[:, h, -1] = 1.0

        # Expand action to full 7D format: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        action_traj_full = torch.cat(
            [
                action_traj[:, :, :3],  # xyz [samples, rollout, 3]
                torch.zeros((samples, rollout, 3), device=mean.device),  # rotation [samples, rollout, 3]
                action_traj[:, :, -1:],  # gripper [samples, rollout, 1]
            ],
            dim=-1,
        )  # [samples, rollout, 7]

        # Call world model once to generate entire rollout
        # Input: initial frame/pose + full action trajectory
        # Output: final frame/pose after all actions
        final_frame, _ = world_model(
            context_frame,      # [samples, 1, HW, D]
            action_traj_full,   # [samples, rollout, 7]
            context_pose        # [samples, 1, 7]
        )
        # Note: final_pose is not used in CEM; only final_frame is used for similarity

        return action_traj_full, final_frame

    def select_topk_action_traj(final_state, goal_state, actions):
        """Get the topk action trajectories that bring us closest to goal"""
        sims = objective(final_state.flatten(1), goal_state.flatten(1))
        indices = sims.topk(topk, largest=False).indices
        selected_actions = actions[indices]
        return selected_actions

    for step in tqdm(range(cem_steps), disable=not verbose):
        # Sample action trajectories and get final frames
        action_traj, final_frame = sample_action_traj()

        # Select top-k actions based on similarity to goal
        selected_actions = select_topk_action_traj(
            final_state=final_frame[:, 0],  # [samples, HW, 3]
            goal_state=goal_frame[:, 0],    # [1, HW, 3] -> broadcast
            actions=action_traj
        )
        # Extract xyz and gripper from selected_actions [topk, rollout, 7]
        # Format: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        # We only optimize xyz (0:3) and gripper (6:7), rotation is always zero
        mean_selected_actions = selected_actions.mean(dim=0)  # [rollout, 7]
        std_selected_actions = selected_actions.std(dim=0)    # [rollout, 7]

        # Extract xyz and gripper for mean/std update
        mean_selected_xyz = mean_selected_actions[..., :3]      # [rollout, 3]
        mean_selected_gripper = mean_selected_actions[..., 6:7]  # [rollout, 1]
        std_selected_xyz = std_selected_actions[..., :3]        # [rollout, 3]
        std_selected_gripper = std_selected_actions[..., 6:7]    # [rollout, 1]

        # -- Update new sampling mean and std based on the top-k samples
        mean = torch.cat(
            [
                mean_selected_xyz * (1.0 - momentum_mean) + mean[..., :3] * momentum_mean,
                mean_selected_gripper * (1.0 - momentum_mean_gripper) + mean[..., -1:] * momentum_mean_gripper,
            ],
            dim=-1,
        )  # [rollout, 4]
        std = torch.cat(
            [
                std_selected_xyz * (1.0 - momentum_std) + std[..., :3] * momentum_std,
                std_selected_gripper * (1.0 - momentum_std_gripper) + std[..., -1:] * momentum_std_gripper,
            ],
            dim=-1,
        )  # [rollout, 4]

        if verbose:
            logger.info(f"CEM step {step}/{cem_steps}: mean={mean.sum(dim=0).tolist()}, std={std.sum(dim=0).tolist()}")

    new_action = torch.cat(
        [
            mean[..., :3],
            torch.zeros((rollout, 3), device=mean.device),
            round_small_elements(mean[..., -1:], 0.25),
        ],
        dim=-1,
    )[None, :]

    return new_action


def compute_new_pose(pose, action):
    """
    Compute new pose from current pose and action.

    The action is assumed to be in the local coordinate frame of the current pose,
    consistent with how actions are generated in action_conditioned datasets.

    :param pose: [B, T=1, 7] - Current pose [x, y, z, roll, pitch, yaw, gripper]
    :param action: [B, T=1, 7] - Action in local frame [dx, dy, dz, droll, dpitch, dyaw, dgripper]
    :returns: [B, T=1, 7] - New pose after applying action
    """
    device, dtype = pose.device, pose.dtype
    pose = pose[:, 0].cpu().numpy()
    action = action[:, 0].cpu().numpy()

    # -- compute delta xyz (transform from local frame to global frame)
    # In action_conditioned, actions are in the local coordinate frame
    prev_rpy = pose[:, 3:6]
    prev_rotm = euler2rotm(prev_rpy)  # [B, 3, 3]
    local_xyz = action[:, :3]  # [B, 3] - action in local frame

    # Transform local action to global frame
    if len(prev_rotm.shape) == 3:  # Multiple poses
        global_xyz = np.array([prev_rotm[i] @ local_xyz[i] for i in range(len(pose))])
    else:  # Single pose
        global_xyz = prev_rotm @ local_xyz

    new_xyz = pose[:, :3] + global_xyz

    # -- compute delta theta
    thetas = pose[:, 3:6]
    delta_thetas = action[:, 3:6]
    matrices = [Rotation.from_euler("xyz", theta, degrees=False).as_matrix() for theta in thetas]
    delta_matrices = [Rotation.from_euler("xyz", theta, degrees=False).as_matrix() for theta in delta_thetas]
    angle_diff = [delta_matrices[t] @ matrices[t] for t in range(len(matrices))]
    angle_diff = [Rotation.from_matrix(mat).as_euler("xyz", degrees=False) for mat in angle_diff]
    new_angle = np.stack([d for d in angle_diff], axis=0)  # [B, 3]

    # -- compute delta gripper
    new_closedness = pose[:, -1:] + action[:, -1:]
    new_closedness = np.clip(new_closedness, 0, 1)

    # -- new pose
    new_pose = np.concatenate([new_xyz, new_angle, new_closedness], axis=-1)
    return torch.from_numpy(new_pose).to(device).to(dtype)[:, None]


def poses_to_diff(start, end):
    """
    :param start: [7]
    :param end: [7]
    """
    try:
        start = start.numpy()
        end = end.numpy()
    except Exception:
        pass

    # --

    s_xyz = start[:3]
    e_xyz = end[:3]
    xyz_diff = e_xyz - s_xyz

    # --

    s_thetas = start[3:6]
    e_thetas = end[3:6]
    s_rotation = Rotation.from_euler("xyz", s_thetas, degrees=False).as_matrix()
    e_rotation = Rotation.from_euler("xyz", e_thetas, degrees=False).as_matrix()
    rotation_diff = e_rotation @ s_rotation.T
    theta_diff = Rotation.from_matrix(rotation_diff).as_euler("xyz", degrees=False)

    # --

    s_gripper = start[-1:]
    e_gripper = end[-1:]
    gripper_diff = e_gripper - s_gripper

    action = np.concatenate([xyz_diff, theta_diff, gripper_diff], axis=0)
    return torch.from_numpy(action)