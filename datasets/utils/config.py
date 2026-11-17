# # Copyright 2021 Toyota Research Institute.  All rights reserved.
#
import importlib
from argparse import Namespace
import yaml
from datasets.utils.data import make_list
from datasets.utils.types import is_dict, is_list, is_namespace


def cfg_has(*args):
    """Check if key is in configuration"""
    if len(args) == 2:
        cfg, name = args
        if not is_list(name):
            return name in cfg.__dict__.keys()
        else:
            return all([n in cfg.__dict__.keys() for n in name])
    elif len(args) == 3:
        cfg, name, default = args
        has = name in cfg.__dict__.keys()
        return cfg.__dict__[name] if has else default
    else:
        raise ValueError('Wrong number of arguments for cfg_has')


def cfg_add_to_dict(dic, cfg, key, i=None):
    """Add configuration key to dictionary"""
    if cfg_has(cfg, key):
        dic[key] = cfg.__dict__[key] if i is None \
            else cfg.__dict__[key][0] if len(cfg.__dict__[key]) == 1 \
            else cfg.__dict__[key][i]


def to_namespace(data):
    """Convert to namespace"""
    for key in data.keys():
        if is_dict(data[key]):
            data[key] = to_namespace(data[key])
    return Config(**data)


def merge_dict(default, config):
    """Merge two dictionaries"""
    if is_namespace(default):
        default = default.__dict__
    for key in config.keys():
        if key not in default.keys():
            default[key] = {}
        if not is_dict(config[key]):
            default[key] = config[key]
        else:
            default[key] = merge_dict(default[key], config[key])
    return default


def update_from_kwargs(cfg, **kwargs):
    if kwargs is not None:
        for key, val in kwargs.items():
            key_split = key.split('.')
            dic = cfg.__dict__
            for k in key_split[:-1]:
                dic = dic[k].__dict__
            dic[key_split[-1]] = val
    return cfg


def recursive_recipe(cfg, super_key=None):
    for key in list(cfg.keys()):
        if is_dict(cfg[key]):
            cfg[key] = recursive_recipe(cfg[key], super_key=key)
        elif key == 'recipe':
            recipe = 'configs/recipes/' + cfg.pop(key)
            if '|' in recipe:
                recipe, super_key = recipe.split('|')
            recipe = read_config(recipe + '.yaml')
            while '.' in super_key:
                split = super_key.split('.')
                recipe = recipe.__dict__[split[0]]
                super_key = '.'.join(split[1:])
            recipe = recipe.__dict__[super_key].__dict__
            cfg = merge_dict(recipe, cfg)
    return cfg


def read_config(path, **kwargs):
    """Read configuration from file"""
    with open(path) as cfg:
        config = yaml.load(cfg, Loader=yaml.FullLoader)
    config = recursive_recipe(config)
    cfg = to_namespace(config)
    if kwargs is not None:
        cfg = update_from_kwargs(cfg, **kwargs)
    return cfg


def load_class(filename, paths, concat=True, methodname=None):
    """
    Look for a file in different locations and return its method with the same name
    Optionally, you can use concat to search in path.filename instead

    Parameters
    ----------
    filename : str
        Name of the file we are searching for
    paths : str or list of str
        Folders in which the file will be searched
    concat : bool
        Flag to concatenate filename to each path during the search
    methodname : str or list of str
        Method name (If None, use filename
                     If it's a string, use it as the methodname
                     If it's a list, use the first methodname found)

    Returns
    -------
    method : Function
        Loaded method
    """
    # If method name is not given, use filename
    methodname = make_list(filename if methodname is None else methodname)
    # for each path in paths
    for path in make_list(paths):
        # Create full path
        path = path.replace('/', '.')
        full_path = '{}.{}'.format(path, filename) if concat else path
        # Get module
        module = importlib.import_module(full_path)
        # Try all method names
        for name in methodname:
            method = getattr(module, name, None)
            # Return if found
            if method is not None:
                return method
    # Didn't find anything
    raise ValueError('Unknown class {}'.format(filename))


def get_from_cfg_list(cfg, key, idx):
    if key not in cfg.__dict__.keys():
        return None
    data = cfg.__dict__[key]
    return data if not is_list(data) else data[idx] if len(data) > 1 else data[0]


class Config(Namespace):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @staticmethod
    def from_file(file):
        return read_config(file)

    @property
    def dict(self):
        return self.__dict__

    def keys(self):
        return self.dict.keys()

    def items(self):
        return self.dict.items()

    def values(self):
        return self.dict.values()

    def has(self, *args):
        return cfg_has(self, *args)
