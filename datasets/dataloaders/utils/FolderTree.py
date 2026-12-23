# Based on code by Toyota Research Institute (TRI-ML/vidar), used with permission.
# Modifications Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import os
from glob import glob
import numpy as np
from datasets.utils.data import make_list, flatten, remove_non_folders
from datasets.utils.types import is_list


class FolderTree:
    """
    Creates a dataset tree folder structure for file loading.

    Parameters
    ----------
    path : str
        Path where dataset is stored
    prefix : str
        Optional prefix for each filename
    sub_folders : list of str
        Optional list of sub_folders located inside each data folder where data is stored
    nested : bool
        If true, go one folder deeper to find scenes
    """
    def __init__(self, path, prefix='', suffix='', sub_folders=('',), deep=1,
                 start=None, finish=None, single_folder=False, nested=False, filter_nested=None,
                 keep_folders=None, remove_folders=None, folders_start=None, remove_files=None,
                 stride=1, context=(), keep_files_fn=None, filter_nested_deep=1):

        # Store context information
        self.context = list(context)
        if 0 not in self.context:
            self.context.append(0)
        self.num_context = 0 if len(self.context) == 0 else max(self.context) - min(self.context)
        self.with_context = self.num_context > 0
        self.min_context = 0 if not self.with_context else min(self.context)

        self.stride = stride
        self.pad_numbers = False

        # Initialize empty folder tree
        self.folder_tree = []

        # If we are providing a file list, treat each line as a scene
        if is_list(path):
            self.folder_tree = [[file] for file in path]
        # If we are providing a folder
        else:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Dataset path does not exist: {path}\n"
                    f"Check your dataset configuration."
                )
            if not os.path.isdir(path):
                raise NotADirectoryError(f"Not a directory: {path}")

            # Get folders
            string = '*' + '/*' * (deep - 1)
            folders = glob(os.path.join(path, string))
            folders = remove_non_folders(folders)
            folders.sort()

            if len(folders) == 0:
                raise ValueError(
                    f"No folders found in: {path}\n"
                    f"Search pattern: {string}\n"
                    f"Check dataset structure."
                )

            # Remove and keep folders as needed
            if keep_folders is not None:
                folders = [f for f in folders if os.path.basename(f) in keep_folders]
            if remove_folders is not None:
                folders = [f for f in folders if os.path.basename(f) not in remove_folders]
            if folders_start is not None:
                folders = flatten(
                    [[f for f in folders if os.path.basename(f).startswith(str(start))] for start in folders_start])

            # If nesting, go one folder deeper in order to find the scenes
            if nested:
                upd_folders = []
                for folder in folders:
                    new_folders = glob(os.path.join(folder, '*'))
                    new_folders = remove_non_folders(new_folders)
                    upd_folders.extend(new_folders)
                folders = upd_folders
                folders.sort()
                if filter_nested is not None:
                    if not is_list(filter_nested):
                        filter_nested = [filter_nested]
                    folders = [f for f in folders if os.path.join(*f.split('/')[-filter_nested_deep:]) in filter_nested]
            if single_folder:
                # Use current folder as the only one
                files = [file for file in folders if file.endswith(suffix)]
                self.folder_tree.append(files)
            else:
                # Populate folder tree
                for folder in folders:
                    if keep_files_fn is not None:
                        keep_files = keep_files_fn(folder=folder)
                    # For each sub-folder
                    for sub_folder in make_list(sub_folders):
                        # Get and sort files in each folder
                        files = glob(os.path.join(folder, sub_folder, '{}*{}'.format(prefix, suffix)))
                        if self.pad_numbers:
                            for i in range(len(files)):
                                pref, suf = files[i].split('/')[:-1], files[i].split('/')[-1]
                                num, ext = suf.split('.')
                                files[i] = '/'.join(pref) + ('/%010d' % int(num)) + '.' + ext
                        files.sort()
                        if start is not None:
                            files = files[start:]
                        if finish is not None:
                            files = files[:finish]
                        if remove_files is not None:
                            for remove in make_list(remove_files):
                                files = [f for f in files if remove not in f]
                        if self.pad_numbers:
                            for i in range(len(files)):
                                pref, suf = files[i].split('/')[:-1], files[i].split('/')[-1]
                                num, ext = suf.split('.')
                                files[i] = '/'.join(pref) + ('/%d' % int(num)) + '.' + ext
                        if self.stride > 1:
                            files = files[::self.stride]
                        if keep_files_fn is not None:
                            files = [f for f in files if os.path.basename(f) in keep_files]
                        # Only store if there are more images than context
                        if len(files) > self.num_context:
                            self.folder_tree.append(files)

        # Prepare additional structures
        self.slices = self.total = None
        self.prepare()

    def __len__(self):
        """Dataset size"""
        return self.total

    def prepare(self):
        if len(self.folder_tree) == 0:
            raise ValueError(
                "Dataset folder tree is empty. No valid files found.\n"
                "Check file naming (prefix/suffix) and sub-folder configuration."
            )
        # Get size of each folder
        self.slices = [len(folder) for folder in self.folder_tree]
        # Compensate for context size
        if self.with_context:
            self.slices = [s - self.num_context for s in self.slices]
        # Create cumulative size and get total
        self.slices = [0] + list(np.cumsum(self.slices))
        self.total = self.slices[-1]

    def get_idxs(self, idx):
        """Get folder and file indexes given dataset index"""
        idx1 = np.searchsorted(self.slices, idx, side='right') - 1
        idx2 = idx - self.slices[idx1]
        return idx1, idx2

    def get_item(self, idx, return_loc=False):
        """Return filename item given index"""
        idx1, idx2 = self.get_idxs(idx)
        item = {0: self.folder_tree[idx1][idx2 - self.min_context]}
        if return_loc:
            return item, idx2 - self.min_context
        else:
            return item

    def get_context(self, idx, remove_target=True):
        """Return forward context given index."""
        idx1, idx2 = self.get_idxs(idx)
        context = {ctx: self.folder_tree[idx1][idx2 - self.min_context + ctx] for ctx in self.context}
        if remove_target:
            for tgt in [0, (0, 0)]:
                if tgt in list(context.keys()):
                    context.pop(tgt)
        return context

    def get_random(self, idx, qty):
        idx1, idx2 = self.get_idxs(idx)

        n, m = len(self.folder_tree[idx1]), self.slices[idx1]
        rnd = np.random.permutation(n)
        rnd = [i for i in rnd if i != idx2]

        idxs = [idx]
        for i in range(qty - 1):
            idxs.append(rnd[i] + m)

        return idxs
