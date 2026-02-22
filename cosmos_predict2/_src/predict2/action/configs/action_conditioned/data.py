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

import os

from hydra.core.config_store import ConfigStore
from megatron.core import parallel_state
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.predict2.action.datasets.dataset_local import Dataset_3D
from cosmos_predict2._src.predict2.action.datasets.dataset_rlds import Dataset_RLDS
from cosmos_predict2._src.predict2.action.datasets.dataset_rlds_multiview import Dataset_RLDS_MultiView

try:
    from cosmos_predict2._src.predict2.action.configs.action_conditioned.experiment.gr00t_customized_gr1 import (
        register_gr00t_customized_gr1_data,
    )
except ImportError:
    register_gr00t_customized_gr1_data = None

# bridge dataset path
base_path = "datasets/bridge/"

train_annotation_path = os.path.join(base_path, "annotation/train")
val_annotation_path = os.path.join(base_path, "annotation/val")
test_annotation_path = os.path.join(base_path, "annotation/test")


# experiment for next-frame prediction
bridge_train_dataset = L(Dataset_3D)(
    train_annotation_path=train_annotation_path,
    val_annotation_path=val_annotation_path,
    test_annotation_path=test_annotation_path,
    video_path=base_path,
    fps_downsample_ratio=1,
    num_action_per_chunk=1,
    cam_ids=[0],
    accumulate_action=False,
    video_size=[256, 320],
    val_start_frame_interval=1,
    mode="train",
)
bridge_val_dataset = L(Dataset_3D)(
    train_annotation_path=train_annotation_path,
    val_annotation_path=val_annotation_path,
    test_annotation_path=test_annotation_path,
    video_path=base_path,
    fps_downsample_ratio=1,
    num_action_per_chunk=1,
    cam_ids=[0],
    accumulate_action=False,
    video_size=[256, 320],
    val_start_frame_interval=1,
    mode="val",
)

# experiment for action-sequence video prediction
bridge_13frame_480_640_train_dataset = L(Dataset_3D)(
    train_annotation_path=train_annotation_path,
    val_annotation_path=val_annotation_path,
    test_annotation_path=test_annotation_path,
    video_path=base_path,
    fps_downsample_ratio=1,
    num_action_per_chunk=12,
    cam_ids=[0],
    accumulate_action=False,
    video_size=[480, 640],
    val_start_frame_interval=1,
    mode="train",
)
bridge_13frame_480_640_val_dataset = L(Dataset_3D)(
    train_annotation_path=train_annotation_path,
    val_annotation_path=val_annotation_path,
    test_annotation_path=test_annotation_path,
    video_path=base_path,
    fps_downsample_ratio=1,
    num_action_per_chunk=12,
    cam_ids=[0],
    accumulate_action=False,
    video_size=[480, 640],
    val_start_frame_interval=1,
    mode="val",
)


# ------------------------------------------------------------
# RLDS dataset configuration (LeRobot format)
# ------------------------------------------------------------

rlds_base_path = os.environ.get("RLDS_DATASET_PATH", "datasets/")
rlds_camera_key = os.environ.get("RLDS_CAMERA_KEY", "observation.image.hand")
rlds_num_action_per_chunk = int(os.environ.get("NUM_ACTION_PER_CHUNK", "12"))

rlds_train_dataset = L(Dataset_RLDS)(
    dataset_path=rlds_base_path,
    video_size=[480, 640],
    fps_downsample_ratio=1,
    num_action_per_chunk=rlds_num_action_per_chunk,
    camera_key=rlds_camera_key,
    action_key="action.relative",
    action_dim=11,
    mode="train",
    action_scale=[20.0, 20.0, 20.0, 20.0, 20.0, 1.0, 20.0, 20.0, 20.0, 20.0, 20.0],
)

rlds_val_dataset = L(Dataset_RLDS)(
    dataset_path=rlds_base_path,
    video_size=[480, 640],
    fps_downsample_ratio=1,
    num_action_per_chunk=rlds_num_action_per_chunk,
    camera_key=rlds_camera_key,
    action_key="action.relative",
    action_dim=11,
    mode="val",
    action_scale=[20.0, 20.0, 20.0, 20.0, 20.0, 1.0, 20.0, 20.0, 20.0, 20.0, 20.0],
)

# ------------------------------------------------------------
# Multiview RLDS dataset configuration
# ------------------------------------------------------------

# Determine text-conditioned views from RLDS_MULTIVIEW_TEXT_MODE.
# Choices:
#   "hand_only" - only hand camera (view 0) gets text  [default]
#   "head_only" - only head camera (view 1) gets text
#   "both"      - both cameras get text
#   "none"      - neither camera gets text
_MULTIVIEW_TEXT_MODE_MAP = {
    "hand_only": [0],
    "head_only": [1],
    "both": [0, 1],
    "none": [],
}
_rlds_text_mode = os.environ.get("RLDS_MULTIVIEW_TEXT_MODE", "hand_only")
if _rlds_text_mode not in _MULTIVIEW_TEXT_MODE_MAP:
    raise ValueError(
        f"Invalid RLDS_MULTIVIEW_TEXT_MODE '{_rlds_text_mode}'. "
        f"Must be one of: {list(_MULTIVIEW_TEXT_MODE_MAP.keys())}"
    )
_rlds_text_conditioned_views = _MULTIVIEW_TEXT_MODE_MAP[_rlds_text_mode]

rlds_multiview_train_dataset = L(Dataset_RLDS_MultiView)(
    dataset_path=rlds_base_path,
    video_size=[480, 640],
    fps_downsample_ratio=1,
    num_action_per_chunk=12,
    camera_keys=["observation.image.hand", "observation.image.head"],
    text_conditioned_views=_rlds_text_conditioned_views,
    action_key="action.relative",
    action_dim=11,
    mode="train",
    action_scale=[20.0, 20.0, 20.0, 20.0, 20.0, 1.0, 20.0, 20.0, 20.0, 20.0, 20.0],
)

rlds_multiview_val_dataset = L(Dataset_RLDS_MultiView)(
    dataset_path=rlds_base_path,
    video_size=[480, 640],
    fps_downsample_ratio=1,
    num_action_per_chunk=12,
    camera_keys=["observation.image.hand", "observation.image.head"],
    text_conditioned_views=_rlds_text_conditioned_views,
    action_key="action.relative",
    action_dim=11,
    mode="val",
    action_scale=[20.0, 20.0, 20.0, 20.0, 20.0, 1.0, 20.0, 20.0, 20.0, 20.0, 20.0],
)

# ------------------------------------------------------------


# create dataloader for each dataset
def get_sampler(dataset):
    return DistributedSampler(
        dataset,
        num_replicas=parallel_state.get_data_parallel_world_size(),
        rank=parallel_state.get_data_parallel_rank(),
        shuffle=True,
        seed=0,
    )


def build_webdataset(webdataset_instance, **kwargs):
    """Helper function to build WebDataset from a WebDataset instance.

    WebDatasets need to call build_dataset() to get the actual iterable dataset
    that can be used with DataLoader.

    Args:
        webdataset_instance: An instantiated WebDataset object.
        **kwargs: Additional parameters to override on the webdataset instance
            before building. This allows experiment configs to override parameters
            like gripper_rescale_factor, num_action_per_chunk, etc.
    """
    # Apply any parameter overrides to the webdataset instance
    for key, value in kwargs.items():
        if hasattr(webdataset_instance, key):
            setattr(webdataset_instance, key, value)
    return webdataset_instance.build_dataset()


bridge_train_dataloader = L(DataLoader)(
    dataset=bridge_train_dataset,
    sampler=L(get_sampler)(dataset=bridge_train_dataset),
    batch_size=1,
    drop_last=True,
)
bridge_val_dataloader = L(DataLoader)(
    dataset=bridge_val_dataset,
    sampler=L(get_sampler)(dataset=bridge_val_dataset),
    batch_size=1,
    drop_last=True,
)

bridge_13frame_480_640_train_dataloader = L(DataLoader)(
    dataset=bridge_13frame_480_640_train_dataset,
    sampler=L(get_sampler)(dataset=bridge_13frame_480_640_train_dataset),
    batch_size=1,
    drop_last=True,
)
bridge_13frame_480_640_val_dataloader = L(DataLoader)(
    dataset=bridge_13frame_480_640_val_dataset,
    sampler=L(get_sampler)(dataset=bridge_13frame_480_640_val_dataset),
    batch_size=1,
    drop_last=True,
)

# RLDS dataloaders
rlds_train_dataloader = L(DataLoader)(
    dataset=rlds_train_dataset,
    sampler=L(get_sampler)(dataset=rlds_train_dataset),
    batch_size=1,
    drop_last=True,
)
rlds_val_dataloader = L(DataLoader)(
    dataset=rlds_val_dataset,
    sampler=L(get_sampler)(dataset=rlds_val_dataset),
    batch_size=1,
    drop_last=True,
)

# Multiview RLDS dataloaders
rlds_multiview_train_dataloader = L(DataLoader)(
    dataset=rlds_multiview_train_dataset,
    sampler=L(get_sampler)(dataset=rlds_multiview_train_dataset),
    batch_size=1,
    drop_last=True,
)
rlds_multiview_val_dataloader = L(DataLoader)(
    dataset=rlds_multiview_val_dataset,
    sampler=L(get_sampler)(dataset=rlds_multiview_val_dataset),
    batch_size=1,
    drop_last=True,
)


def register_training_and_val_data():
    cs = ConfigStore.instance()
    from cosmos_predict2._src.predict2.configs.common.mock_data import MOCK_DATA_INTERLEAVE_CONFIG

    # Always register mock dataloaders to satisfy defaults when not overridden
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="mock",
        node=MOCK_DATA_INTERLEAVE_CONFIG,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="mock",
        node=MOCK_DATA_INTERLEAVE_CONFIG,
    )

    cs.store(
        group="data_train",
        package="dataloader_train",
        name="bridge_train",
        node=bridge_train_dataloader,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="bridge_val",
        node=bridge_val_dataloader,
    )

    # 13 frame 480 640
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="bridge_13frame_480_640_train",
        node=bridge_13frame_480_640_train_dataloader,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="bridge_13frame_480_640_val",
        node=bridge_13frame_480_640_val_dataloader,
    )

    # RLDS format dataloaders
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="rlds_train",
        node=rlds_train_dataloader,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="rlds_val",
        node=rlds_val_dataloader,
    )

    # Multiview RLDS format dataloaders
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="rlds_multiview_train",
        node=rlds_multiview_train_dataloader,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="rlds_multiview_val",
        node=rlds_multiview_val_dataloader,
    )

    # Register gr00t_customized_gr1 data
    if register_gr00t_customized_gr1_data is not None:
        register_gr00t_customized_gr1_data()
