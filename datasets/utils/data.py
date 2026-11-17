# # Copyright 2021 Toyota Research Institute.  All rights reserved.
#
import os
from datasets.utils.types import is_list, is_double_list, is_tuple, is_dict


def flatten(lst):
    """Flatten a list of lists into a list"""
    return [item for ls in lst for item in ls] if is_double_list(lst) else lst


def keys_with(dic, string, without=()):
    """Return keys from a dictionary that contain a certain string"""
    return [key for key in dic if string in key and not any(w in key for w in make_list(without))]


def keys_in(dic, keys):
    """Return only keys in a dictionary"""
    return [key for key in keys if key in dic]


def make_list(var, n=None):
    """
    Wraps the input into a list, and optionally repeats it to be size n

    Parameters
    ----------
    var : Any
        Variable to be wrapped in a list
    n : int
        How much the wrapped variable will be repeated

    Returns
    -------
    var_list : list[Any]
        List generated from var
    """
    var = var if is_list(var) or is_tuple(var) else [var]
    if n is None:
        return var
    else:
        assert len(var) == 1 or len(var) == n, 'Wrong list length for make_list'
        return var * n if len(var) == 1 else var


def remove_nones_dict(data):
    new_data = {}
    for key in data.keys():
        if is_dict(data[key]):
            new_data[key] = remove_nones_dict(data[key])
        elif data[key] is not None:
            new_data[key] = data[key]
    return new_data


def remove_non_folders(folders):
    return [folder for folder in folders if os.path.isdir(folder)]
