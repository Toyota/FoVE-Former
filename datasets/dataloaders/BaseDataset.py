# Based on code by Toyota Research Institute (TRI-ML/vidar), used with permission.
# Modifications Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import os
from abc import ABC
import cv2
from torch.utils.data import Dataset
from datasets.utils.types import is_list
from datasets.dataloaders.utils.misc import make_relative_pose
from datasets.dataloaders.utils.misc import update_dict, update_dict_nested
import numpy as np


class BaseDataset(Dataset, ABC):
    def __init__(self, path, split=None, tag=None, base_tag=None, make_relative=True,
                 context=(), cameras=(0,), labels=(), labels_context=(), fixed_idx=None, pseudo_depth_src=None,
                 pseudo_depth_ext="png", warp_src=None, warp_ext="npy",
                 keep_folders=None, overlap_thr=0.0, rgb_extension=None, depth_extension=None,
                 data_transform=None, data_gt_transform=None, normalize_flow=True, **kwargs):
        super().__init__()

        self.path = path
        self.labels = labels
        self.labels_context = labels_context
        self.cameras = cameras
        self.data_transform = data_transform
        self.data_gt_transform = data_gt_transform
        self.tag = tag if tag is not None else base_tag
        self.make_relative = make_relative
        self.split = split
        self.fixed_idx = fixed_idx
        self.pseudo_depth_src = pseudo_depth_src
        self.pseudo_depth_ext = pseudo_depth_ext
        self.warp_src = warp_src
        self.warp_ext = warp_ext
        self.normalize_flow = normalize_flow
        self.keep_folders = keep_folders
        self.overlap_thr = overlap_thr
        self.rgb_extension = rgb_extension
        self.depth_extension = depth_extension
        assert "." not in self.pseudo_depth_ext, \
            "Remove dot from pseudo_depth_ext: `{}` is set now".format(pseudo_depth_ext)
        assert "." not in self.warp_ext, "Remove dot from warp_ext: `{}` is set now".format(warp_ext)

        self.num_cameras = len(cameras) if is_list(cameras) else cameras

        self.bwd_contexts = [ctx for ctx in context if ctx < 0]
        self.fwd_contexts = [ctx for ctx in context if ctx > 0]

        self.bwd_context = 0 if len(context) == 0 else - min(0, min(context))
        self.fwd_context = 0 if len(context) == 0 else max(0, max(context))

        self.context = [v for v in range(- self.bwd_context, 0)] + \
                       [v for v in range(1, self.fwd_context + 1)]

        self.num_context = self.bwd_context + self.fwd_context
        self.with_context = self.num_context > 0

        self.base_pose = None

    def load_pseudo_depth(self, filename: str, normalize=False) -> np.ndarray:
        """Load png depth which is once stored with scaled to 0 ~ 60000 """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Pseudo depth file not found: {filename}")

        try:
            raw_pseudo_dep = cv2.imread(filename, cv2.IMREAD_ANYDEPTH).astype(np.uint16)
            return (raw_pseudo_dep / raw_pseudo_dep.max()).astype(np.float32) if normalize else raw_pseudo_dep
        except Exception as e:
            raise RuntimeError(f"Error loading pseudo depth: {filename}\n{e}")

    def initialize_sample(self, idx):
        return {
            'idx': idx,
            'tag': self.tag,
            'timestep': idx + self.bwd_context,
        }

    def post_process_sample(self, sample):
        if self.base_pose is not None:
            for key in sample['pose'].keys():
                sample['pose'][key] = sample['pose'][key] @ self.base_pose
        if self.make_relative:
            sample = make_relative_pose(sample)
        if self.data_transform:
            sample = self.data_transform(sample)
        return sample

    def add_data(self, filename, sample, time_cam):
        update_dict(sample, 'filename', time_cam, filename)
        if self.with_rgb:
            update_dict(sample, 'rgb', time_cam,
                        self.get_rgb(filename))
        if self.with_intrinsics:
            update_dict(sample, 'intrinsics', time_cam,
                        self.get_intrinsics(filename))
        if self.with_pose:
            update_dict(sample, 'pose', time_cam,
                        self.get_pose(filename))
        if self.with_depth:
            update_dict(sample, 'depth', time_cam,
                        self.get_depth(filename))
        if self.with_warp:
            update_dict_nested(sample, 'warp', time_cam, (time_cam[0] - 1, time_cam[1]),
                               self.get_warp(filename, 'bwd'))
            update_dict_nested(sample, 'warp', time_cam, (time_cam[0] + 1, time_cam[1]),
                               self.get_warp(filename, 'fwd'))
        if self.with_scene_flow:
            update_dict_nested(sample, 'scene_flow', time_cam, (time_cam[0] - 1, time_cam[1]),
                               self.get_scene_flow(filename, 'bwd'))
            update_dict_nested(sample, 'scene_flow', time_cam, (time_cam[0] + 1, time_cam[1]),
                               self.get_scene_flow(filename, 'fwd'))

        return sample

    def add_data_context(self, filename, sample, time_cam):
        update_dict(sample, 'filename', time_cam, filename)
        if self.with_rgb_context:
            update_dict(sample, 'rgb', time_cam,
                        self.get_rgb(filename))
        if self.with_intrinsics_context:
            update_dict(sample, 'intrinsics', time_cam,
                        self.get_intrinsics(filename))
        if self.with_pose_context:
            update_dict(sample, 'pose', time_cam,
                        self.get_pose(filename))
        if self.with_depth_context:
            update_dict(sample, 'depth', time_cam,
                        self.get_depth(filename))
        if self.with_warp_context:
            if self.within_context(time_cam[0], 'bwd'):
                update_dict_nested(sample, 'warp', time_cam, (time_cam[0] - 1, time_cam[1]),
                                   self.get_warp(filename, 'bwd'))
            if self.within_context(time_cam[0], 'fwd'):
                update_dict_nested(sample, 'warp', time_cam, (time_cam[0] + 1, time_cam[1]),
                                   self.get_warp(filename, 'fwd'))
        if self.with_scene_flow_context:
            if self.within_context(time_cam[0], 'bwd'):
                update_dict_nested(sample, 'scene_flow', time_cam, (time_cam[0] - 1, time_cam[1]),
                                   self.get_scene_flow(filename, 'bwd'))
            if self.within_context(time_cam[0], 'fwd'):
                update_dict_nested(sample, 'scene_flow', time_cam, (time_cam[0] + 1, time_cam[1]),
                                   self.get_scene_flow(filename, 'fwd'))
        return sample

    def add_dummy_data(self, sample, time_cam):
        if self.with_dummy_intrinsics:
            w, h = sample['rgb'][time_cam].size
            update_dict(sample, 'intrinsics', time_cam,
                        np.array([[w, 0, w / 2], [0, h, h / 2], [0, 0, 1]]))
        if self.with_dummy_pose:
            update_dict(sample, 'pose', time_cam, np.eye(4))
        if self.with_dummy_depth:
            update_dict(sample, 'depth', time_cam, np.zeros(sample['rgb'][time_cam].size[::-1]))
        return sample

    def add_dummy_data_context(self, sample, time_cam):
        if self.with_dummy_intrinsics_context:
            update_dict(sample, 'intrinsics', time_cam, np.eye(3))
        if self.with_dummy_pose_context:
            update_dict(sample, 'pose', time_cam, np.eye(4))
        if self.with_dummy_depth_context:
            update_dict(sample, 'depth', time_cam, np.zeros(sample['rgb'][time_cam].size[::-1]))
        return sample

    def relative_path(self, filename):
        return {key: os.path.splitext(val.replace(self.path + '/', ''))[0]
                for key, val in filename.items()}

    # Label properties

    def within_context(self, time, direction):
        if len(self.context) == 0:
            return False
        if direction == 'bwd':
            return time > (self.context[0] if self.context[0] < 0 else 0)
        elif direction == 'fwd':
            return time < (self.context[-1] if self.context[-1] > 0 else 0)
        else:
            raise ValueError('Invalid context direction')

    @property
    def with_rgb(self):
        return True

    @property
    def with_rgb_context(self):
        return True

    @property
    def with_intrinsics(self):
        return 'intrinsics' in self.labels

    @property
    def with_dummy_intrinsics(self):
        return 'dummy_intrinsics' in self.labels

    @property
    def with_intrinsics_context(self):
        return 'intrinsics' in self.labels_context

    def with_dummy_intrinsics_context(self):
        return 'dummy_intrinsics' in self.labels_context

    @property
    def with_depth(self):
        return 'depth' in self.labels

    @property
    def with_pseudo_depth(self):
        return 'pseudo_depth' in self.labels

    @property
    def with_dummy_depth(self):
        return 'dummy_depth' in self.labels

    @property
    def with_depth_context(self):
        return 'depth' in self.labels_context

    def with_dummy_depth_context(self):
        return 'dummy_depth' in self.labels_context

    @property
    def with_pseudo_depth_context(self):
        return 'pseudo_depth' in self.labels_context

    @property
    def with_pose(self):
        return 'pose' in self.labels

    @property
    def with_dummy_pose(self):
        return 'dummy_pose' in self.labels

    @property
    def with_pose_context(self):
        return 'pose' in self.labels_context

    @property
    def with_dummy_pose_context(self):
        return 'dummy_pose' in self.labels_context

    @property
    def with_extrinsics(self):
        return 'extrinsics' in self.labels

    @property
    def with_extrinsics_context(self):
        return 'extrinsics' in self.labels_context

    @property
    def with_warp(self):
        return 'warp' in self.labels

    @property
    def with_warp_context(self):
        return 'warp' in self.labels_context

    @property
    def with_scene_flow(self):
        return 'scene_flow' in self.labels

    @property
    def with_scene_flow_context(self):
        return 'scene_flow' in self.labels_context

    @property
    def with_motion_mask(self):
        return 'motion_mask' in self.labels

    @property
    def with_valid_warp(self):
        return 'valid_warp' in self.labels

    @property
    def with_valid_warp_context(self):
        return 'valid_warp' in self.labels_context

    @property
    def with_semantic(self):
        return 'semantic' in self.labels

    @property
    def with_semantic_context(self):
        return 'semantic' in self.labels_context

    @property
    def with_valid_gt(self):
        return 'valid_gt' in self.labels
