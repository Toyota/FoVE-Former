# Based on code by Toyota Research Institute (TRI-ML/vidar), used with permission.
# Modifications Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

# Gradually moving to the DDAD ...
import copy
from itertools import product
import json
import os
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from typing import Any, Dict, List
from functools import partial
import torch
from datasets.dataloaders.BaseDataset import BaseDataset
from datasets.dataloaders.utils.FolderTree import FolderTree
from datasets.dataloaders.utils.misc import update_dict, invert_pose
from datasets.utils.config import Config
from datasets.utils.read import read_image, read_bin_as_bool_array
from datasets.utils.types import is_int

# TODO remove dependencied on vidar to simplfy the module

# Swap x to z, y to x, z to -y ...
UE2EDN = np.array(
    [[0.000, 1.000, 0.000, 0.000],
     [0.000, 0.000, -1.00, 0.000],
     [1.000, 0.000, 0.000, 0.000],
     [0.000, 0.000, 0.000, 1.000]
     ]
)


def make_keep_files(folder, path_to_top, top_dir_name, col_overlap="overlap_ratio", thr1=0.0,
                    col_offscreen="off_screen_points", thr2=0.0, filename="overlap_ratio.csv"):
    # make csv file path
    # folder is like './data/SimIS/city_easy_jpg/00001' (sample directory level)
    # csv is at sample directory level: './data/SimIS/city_easy_jpg/00001/overlap_ratio.csv'
    csv_filepath = os.path.join(folder, filename)
    # read csv and filter
    if os.path.exists(csv_filepath):
        df = pd.read_csv(csv_filepath)
        filtered_df = df[(df[col_overlap] > thr1) & (df[col_offscreen] <= thr2)]
        file_names = filtered_df['filename'].apply(lambda x: x.split('/')[-1]).tolist()
        file_names = [f.replace(".png", ".jpg") for f in file_names]
    else:
        file_names = []
    return file_names


class UE4ISDataset(BaseDataset):
    def __init__(self, depth_type=None, prefix='input', resolution=None, by_json=True,
                 gt_augmentation: Config = None, warp_src=None, warp_ext='npy',
                 base_camera=None, num_images=None, keep_folders=None, data_aug_mode=None,
                 warping_mask_ext='npy', overlap_column="overlap_ratio", augmentation_p=0.1, **kwargs):
        super().__init__(**kwargs, base_tag='UE4IS')

        self.impremented_cameras = ('1', '2', 'gt')

        self.prefix = prefix
        self.depth_type = depth_type
        self.base_camera = self.cameras[0] if base_camera is None else base_camera
        self.by_json = by_json

        resolution = '' if resolution is None else '_%d_%d' % tuple(resolution)

        self.rgb_folder = f'rgb{resolution}'
        self.pose_folder = 'pose'
        self.depth_folder = f'depth{resolution}'

        if self.rgb_extension is None:
            self.rgb_extension = '.png' if resolution == '' else '.jpg'
        elif self.rgb_extension[0] != ".":
            self.rgb_extension = "." + self.rgb_extension

        if self.depth_extension is None:
            self.depth_extension = '.png' if resolution == '' else '.jpg'
        elif self.depth_extension[0] != ".":
            self.depth_extension = "." + self.depth_extension

        self.warp_src = warp_src
        self.warp_ext = warp_ext
        self.warping_mask_ext = warping_mask_ext
        self.overlap_column = overlap_column
        self.keep_folders = keep_folders

        self.optflow_folder = 'optflow'
        self.optflow_mask_folder = 'optflow_mask'
        self.eval_mask_folder = 'eval_mask'
        self.eval_convex_mask_folder = 'eval_convex_mask'

        self.flow_pairs = [(1, 2)]
        self.eval_mask_indeces = [1]

        if 'gt' in self.cameras:
            assert self.cameras[-1] == 'gt', 'Set gt at the last of the `cameras` in .yaml (e.g.) cameras: [[1,2,gt]]'

        # Store variables
        if self.split.endswith('.json'):
            raise NotImplementedError()

        else:
            if self.warp_src is not None:
                keep_file_fn = partial(
                    make_keep_files, path_to_top=self.warp_src,
                    top_dir_name=self.path.split("/")[-1],
                    col_overlap=self.overlap_column, thr1=self.overlap_thr)
            else:
                keep_file_fn = None

            self.rgb_tree = {key: FolderTree(
                self.path,
                context=self.context,
                deep=1,
                keep_folders=keep_folders,
                nested=True,
                filter_nested=self.get_split(self.split, keep_folders),
                filter_nested_deep=2,
                sub_folders=[self.get_camera(key, modality=self.rgb_folder)],
                prefix="rgb",
                keep_files_fn=keep_file_fn,
                single_folder=False,
                suffix=self.rgb_extension,
                remove_folders=None,
                finish=num_images)
                for key in list(set(self.cameras + [self.base_camera]))}

        subsets = self.get_split(self.split, keep_folders)  # 'factory/0000', 'factory_2/0001', ...
        sensors = [self.get_camera(j, modality='') for j in list(set(self.cameras + [self.base_camera]))]
        self.subsets_with_sens = [os.path.join(sbst, sens) for sbst, sens in product(subsets, sensors)]
        self.__sws2file_pose_pairs = {sws: self._sws2_tgt_items(sws, 'pose')
                                      for sws in self.subsets_with_sens}
        self.__sws2file_intrinsics_pairs = {sws: self._sws2_tgt_items(sws, 'intrinsics')
                                            for sws in self.subsets_with_sens}

        # TODO: zero_origin always set automatically so to be fixed if necessary

        if self.warp_src is not None:
            # If warp_src and path are the same (after dataset reorganization), use warp_src directly
            if self.warp_src == self.path:
                pre_generated_flow_top = self.warp_src
                self.len_remove_prefix_from_path = len(self.warp_src.split("/"))
            else:
                # Legacy behavior: warp_src points to a different location
                top_dir_name = self.path.split("/")[-1]  # (e.g) 'SimIS' (from '<paht>/<to>/SimIS')
                pre_generated_flow_top = os.path.join(self.warp_src, top_dir_name)
                self.len_remove_prefix_from_path = self.path.split("/").index(top_dir_name)
            assert os.path.exists(pre_generated_flow_top), "Generated OpticalFlow is not found in {}".format(
                pre_generated_flow_top)

        self.data_aug_mode = data_aug_mode
        self.p = augmentation_p
        if self.data_aug_mode is not None:
            raise ValueError(
                f"data_aug_mode={self.data_aug_mode!r} is not supported; "
                "photometric augmentation is not used in the released configurations (set it to null)."
            )

    "%%% Commons methods %%%"

    def __len__(self):
        """Dataset length"""
        return len(self.rgb_tree[self.base_camera]) if self.fixed_idx is None else 1

    def get_camera(self, key, modality=''):
        suffix = '/' + modality if modality != '' else ''
        if is_int(key):
            return f'{self.prefix}%d' % key + suffix
        elif key == 'gt':
            return key + suffix
        else:
            raise NotImplementedError()

    def get_split(self, split, folders=None):
        """Parse split to get relevant scenes

        Parameters
        ----------
        split

        Returns
        -------
        List[str]
            Path to specify one single subsets (e.g.) ['factory/0000']

        """
        if split == 'full':
            return self._get_full_subsets(folders)
        else:
            return self._get_specified_subsets(split, folders)
            # raise NotImplementedError()

    def get_flow_dst_ids(self, cam):
        return [id_dst for id_src, id_dst in self.flow_pairs if cam == id_src]

    def camera2idx(self, cam):
        for idx, impremented_camera in enumerate(self.impremented_cameras):
            if cam == impremented_camera:
                return idx
        return -1

    @staticmethod
    def get_rgb(filename):
        """Get images from filename"""
        return read_image(filename, mode='RGB')  # BGR?

    def get_intrinsics(self, filename) -> np.ndarray:
        """Get intrinsics from filename"""
        if self.by_json:
            sws = self._filename2sws(filename)
            intrinsics_raw = self.__sws2file_intrinsics_pairs[sws][filename]
            K = np.eye(3).astype(np.float32)
            K[0, 0] = intrinsics_raw['fx']
            K[0, 2] = intrinsics_raw['cx']
            K[1, 1] = intrinsics_raw['fy']
            K[1, 2] = intrinsics_raw['cy']
            return K
        else:
            raise NotImplementedError()

    def get_pose(self, filename) -> np.ndarray:
        """Get pose from filename"""
        if self.by_json:
            sws = self._filename2sws(filename)
            pose_raw = self.__sws2file_pose_pairs[sws][filename]
            T = self.ue4_quot2lhc_mat(pose_raw)
            return UE2EDN @ invert_pose(T)  # to camera coordinate
        else:
            raise NotImplementedError()

    def get_depth(self, filename):
        """Get depth from filename"""
        filename = filename.replace(self.rgb_folder, self.depth_folder)[:-4] + self.depth_extension
        return cv2.imread(filename, cv2.IMREAD_ANYDEPTH).astype(np.uint16).astype(np.float32) / 256

    def get_warp(self, filename, cam):
        bottom_path = filename.split("/")[self.len_remove_prefix_from_path:]
        if self.warp_ext != "" and os.path.splitext(bottom_path[-1])[1:] != self.warp_ext:
            bottom_path[-1] = bottom_path[-1][:-4] + "." + self.warp_ext
        warps = {}
        for idx in self.get_flow_dst_ids(self.camera2idx(str(cam))):
            bottom_path[-2] = self.optflow_folder + self.impremented_cameras[idx]
            fullpath = os.path.join(self.warp_src, *bottom_path)
            if os.path.exists(fullpath):
                warp = np.load(fullpath).astype(np.float32).transpose(1, 2, 0)
                # If bottom_path[-3] == "gt", Note that normalization is done at the input resolution.
                if self.normalize_flow:
                    h, w, _ = warp.shape
                    warp[..., 0] = warp[..., 0] * 2 / w  # [-1, 1]
                    warp[..., 1] = warp[..., 1] * 2 / h
                warps[(0, idx)] = warp
        return warps

    def load_warping_mask(self, filepath):
        if self.warping_mask_ext == "npy":
            warping_mask = np.load(filepath)
        elif self.warping_mask_ext == "bin":
            warping_mask = read_bin_as_bool_array(filepath)
        else:
            raise NotImplementedError()
        return warping_mask.astype(np.float32)

    def get_valid_warp(self, filename, cam):
        bottom_path = filename.split("/")[self.len_remove_prefix_from_path:]
        if self.warping_mask_ext != "" and os.path.splitext(bottom_path[-1])[1:] != self.warping_mask_ext:
            bottom_path[-1] = bottom_path[-1][:-4] + "." + self.warping_mask_ext
        warp_masks = {}
        for idx in self.get_flow_dst_ids(self.camera2idx(str(cam))):
            bottom_path[-2] = self.optflow_mask_folder + self.impremented_cameras[idx]
            fullpath = os.path.join(self.warp_src, *bottom_path)
            if os.path.exists(fullpath):
                warp_masks[(0, idx)] = self.load_warping_mask(fullpath)
        return warp_masks

    def get_valid_gt(self, filename, cam):
        assert cam == "gt", "must be gt"
        bottom_path = filename.split("/")[self.len_remove_prefix_from_path:]
        if self.warping_mask_ext != "" and os.path.splitext(bottom_path[-1])[1:] != self.warping_mask_ext:
            bottom_path[-1] = bottom_path[-1][:-4] + "." + self.warping_mask_ext
        eval_masks = {}
        for idx, cam_tgt in enumerate(self.impremented_cameras):
            if idx not in self.eval_mask_indeces:
                continue
            tgt_name = "" if cam_tgt == "gt" else cam_tgt
            eval_masks[(0, idx)] = {}
            if cam_tgt != "1":
                bottom_path[-2] = self.eval_mask_folder + tgt_name
                fullpath = os.path.join(self.warp_src, *bottom_path)
                if os.path.exists(fullpath):
                    eval_masks[(0, idx)]["raw"] = self.load_warping_mask(fullpath)
            bottom_path[-2] = self.eval_convex_mask_folder + tgt_name
            fullpath = os.path.join(self.warp_src, *bottom_path)
            if os.path.exists(fullpath):
                eval_masks[(0, idx)]["convex"] = self.load_warping_mask(fullpath)
        return eval_masks

    def __getitem__(self, idx, force_camera=None):
        """Get dataset sample given an index"""

        if self.fixed_idx is not None:
            idx = self.fixed_idx

        # Initialize sample
        sample = self.initialize_sample(idx)
        gt_sample = None

        # Loop over all requested cameras
        for cam_idx, cam in enumerate(self.cameras if force_camera is None else [force_camera]):

            # Get target filename and prepare key tuple
            filename = self.rgb_tree[cam].get_item(idx)[0]
            time_cam = (0, cam_idx)

            if cam == 'gt':
                # As it sample requires different resizing and those correspondences
                # (e.g. intrinsics modification), split the Dict first
                # and then merge after transformation is applied
                gt_sample = self.initialize_sample(idx)
                update_dict(gt_sample, 'filename', time_cam, filename)

                # Add information to the sample dictionary based on label request
                update_dict(gt_sample, 'rgb', time_cam, self.get_rgb(filename))
                if self.with_intrinsics:
                    update_dict(gt_sample, 'intrinsics', time_cam,
                                self.get_intrinsics(filename))
                if self.with_pose:
                    update_dict(gt_sample, 'pose', time_cam,
                                self.get_pose(filename))
                if self.with_depth:
                    update_dict(gt_sample, 'depth', time_cam,
                                self.get_depth(filename))
                if self.with_warp:
                    update_dict(gt_sample, 'warp', time_cam,
                                self.get_warp(filename, cam))
                if self.with_valid_warp:
                    update_dict(gt_sample, 'valid_warp', time_cam,
                                self.get_valid_warp(filename, cam))
                if self.with_valid_gt:
                    update_dict(gt_sample, 'valid_gt', time_cam,
                                self.get_valid_gt(filename, cam))
                continue

            update_dict(sample, 'filename', time_cam, filename)

            # Add information to the sample dictionary based on label request
            update_dict(sample, 'rgb', time_cam, self.get_rgb(filename))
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
                update_dict(sample, 'warp', time_cam,
                            self.get_warp(filename, cam))
            if self.with_valid_warp:
                update_dict(sample, 'valid_warp', time_cam,
                            self.get_valid_warp(filename, cam))

            # If includes context
            if self.with_context:
                raise NotImplementedError('Dataset is not timeseries sorting')

        if len(self.cameras) > 1:
            # Update base camera to set the pose[(0,0)] always gives identity
            self.base_pose = invert_pose(sample['pose'][(0, 0)])  # TODO Check whether correct or NOT via visualization

        # Return post-processed sample
        # [WARN] Methods 'post_process_##' are all DESTRUCTIVE so
        pp_sample = self.post_process_sample(sample)
        pp_gt_sample = self.post_process_gt(gt_sample)
        merged = self.merge_sample(samples=pp_sample, gt_sample=pp_gt_sample)

        return merged

    "%%% Unique methods %%%"


    def merge_sample(self, samples, gt_sample):
        if gt_sample is None:
            return samples
        else:
            return_sample = copy.deepcopy(samples)
            # share keys
            for key in return_sample.keys():
                if key in ('filename', 'rgb', 'intrinsics', 'pose', 'depth', 'warp', 'valid_warp'):
                    return_sample[key].update(gt_sample[key])
            # gt only keys
            for key in gt_sample.keys():
                if key in ('valid_gt'):
                    return_sample[key] = gt_sample[key]
            return return_sample

    def post_process_gt(self, arg_sample):
        if arg_sample is not None:
            for key in arg_sample['pose'].keys():
                arg_sample['pose'][key] = arg_sample['pose'][key] @ self.base_pose
            if self.data_gt_transform:
                arg_sample = self.data_gt_transform(arg_sample)
            return arg_sample
        else:
            return None

    def _get_full_subsets(self, folders=None) -> List[str]:
        lst = []
        envs = os.listdir(self.path)
        envs = [env for env in envs if os.path.isdir(os.path.join(self.path, env))]
        if folders is not None:
            envs = [env for env in envs if env in folders]
        path2envs = [os.path.join(self.path, env_dirname) for env_dirname in envs]
        for path2env, env in zip(path2envs, envs):
            lst_tmp = [os.path.join(env, subset) for subset in os.listdir(path2env)]
            lst_tmp = [f for f in lst_tmp if os.path.isdir(os.path.join(self.path, f))]
            lst += lst_tmp
        return lst

    def _get_specified_subsets(self, split, folders=None) -> List[str]:
        lst = []
        envs = os.listdir(self.path)
        envs = [env for env in envs if os.path.isdir(os.path.join(self.path, env))]
        if folders is not None:
            envs = [env for env in envs if env in folders]
        for env in envs:
            lst_tmp = [os.path.join(env, subset) for subset in self._get_split_subsets(env, split)]
            lst_tmp = [f for f in lst_tmp if os.path.isdir(os.path.join(self.path, f))]
            lst += lst_tmp
        return lst

    def _get_split_subsets(self, folder, split):
        """Parse split to get relevant scenes"""
        with open(os.path.join(self.path, folder, split), "r") as read_content:
            data = read_content.readlines()
        data = [datum.replace("\n", "") for datum in data]
        return data

    def _sws2_tgt_items(self, subset_with_sensor: str, tgt_item: str = 'pose') -> Dict[str, Dict[str, Any]]:
        """

        Parameters
        ----------
        subset_with_sensor: str
        tgt_item: str

        Returns
        -------
        Dict[str, Dict[str, Any]]


        """
        json_path = os.path.join(self.path, subset_with_sensor, 'config.json')
        with open(json_path, "r") as read_content:
            data = json.load(read_content)
        tgt_item = self.filename2item(json_data=data,
                                      target_key=tgt_item,
                                      add_abs_path=os.path.join(self.path, subset_with_sensor, self.rgb_folder),
                                      extension=self.rgb_extension)
        return tgt_item

    @staticmethod
    def filename2item(json_data: Dict[str, List[Dict[str, Any]]],
                      target_key: str = 'pose',
                      add_abs_path: str = '',
                      extension: str = None
                      ) -> Dict[str, Any]:
        ret = {}
        for data in json_data['data']:
            image_infos = data['datum']['image']
            new_k = image_infos['filename'].split('/')[-1]  # 'rgb_0050.png'
            if (extension is not None) and (os.path.splitext(new_k)[1] != extension):
                new_k = os.path.splitext(new_k)[0] + extension
            if add_abs_path != '':
                new_k = os.path.join(add_abs_path, new_k)
            new_v = image_infos[target_key]
            ret.update({new_k: new_v})
        return ret

    def _filename2sws(self, filename) -> str:
        """ Return subsets_with_sensor name from raw rgb filename
        (e.g.) <path>/scene/0000/input1/rgb_hoge/rgb_000000.png -->  scene/0000/input1"""
        to_rgb_dirname = os.path.dirname(filename)  # <path>/scene/0000/input1/rgb_hoge/
        to_rgb_dirname = to_rgb_dirname[:-(1 + len(self.rgb_folder))]  # '+1' represents the path deliminator '/'
        return to_rgb_dirname[len(self.path) + 1:]

    @staticmethod
    def ue4_quot2lhc_mat(pose_dict: Dict[str, Dict[str, int]]) -> np.ndarray:
        """
        Camera position observed from world coordinate

        Parameters
        ----------
        pose_dict:
            Read output json from UE4's blueprint:
            - Front=x, Left=y, Top=z
            - Rotation is all LEFT-HANDED COORDINATE

        Returns
        -------
        np.ndarray
            Camera pose in the original UE coordinate

        """
        qw, qx, qy, qz = [pose_dict["rotation"][elem] for elem in ["qw", "qx", "qy", "qz"]]
        mat = R.from_quat([qx, qy, qz, qw])  # Assuming that all Left-hand-positive
        tx, ty, tz = [pose_dict["translation"][elem] for elem in ["x", "y", "z"]]
        translation = np.array([[tx, ty, tz]]).T
        pose_mat = np.concatenate([mat.as_matrix(), translation], axis=1)
        return np.concatenate([pose_mat, np.array([[0., 0., 0., 1.]])], axis=0).astype(np.float32)
