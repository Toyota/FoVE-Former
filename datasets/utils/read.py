# Copyright 2020 Toyota Research Institute.  All rights reserved.
import pickle as pkl
import numpy as np
import os
from PIL import Image, ImageOps
from datasets.utils.decorators import iterate1


def read_pickle(filename):
    if not filename.endswith('.pkl'):
        filename += '.pkl'
    return pkl.load(open(filename, 'rb'))


@iterate1
def read_image(path, mode='RGB', invert=False):
    """
    Read an image using PIL

    Parameters
    ----------
    path : str
        Path to the image

    Returns
    -------
    image : PIL Image
        Loaded image
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    try:
        image = Image.open(path)
        if mode != '':
            image = image.convert(mode)
        if invert:
            image = ImageOps.invert(image)
        return image
    except Exception as e:
        raise RuntimeError(f"Failed to load image: {path}\nError: {e}")


@iterate1
def read_depth(file, div=256.):
    """
    Load a depth map from file
    Parameters
    ----------
    file : str
        Depth map filename (.npz or .png or .dpt)

    Returns
    -------
    depth : np.array
        Depth map (invalid pixels are 0) [H,W]
    """
    # If loading a .npz array
    if file.endswith('npz'):
        return np.load(file)['depth']
    # If loading a .png image
    elif file.endswith('png'):
        depth_png = np.array(read_image(file, mode=''), dtype=int)
        return depth_png.astype(np.float) / div
    # Invalid type
    else:
        raise NotImplementedError('Depth extension not supported.')


def read_optical_flow(file):
    if file.endswith('flo'):
        with open(file, 'rb') as f:
            if np.fromfile(f, np.float32, count=1) == 202021.25:
                w = np.fromfile(f, np.int32, count=1)
                h = np.fromfile(f, np.int32, count=1)
                data = np.fromfile(f, np.float32, count=2 * int(w) * int(h))
                return np.resize(data, (int(h), int(w), 2))
    else:
        raise ValueError('Invalid optical flow file')


def read_bin_as_bool_array(filepath):
    with open(filepath, 'rb') as f:
        shape = tuple(np.load(f, allow_pickle=True))
        packed_loaded = np.frombuffer(f.read(), dtype=np.uint8)
    h, w = shape
    arr_loaded = np.unpackbits(packed_loaded)
    if h*w < arr_loaded.size:
        arr_loaded = arr_loaded[:h*w]
    return arr_loaded.reshape(shape)
