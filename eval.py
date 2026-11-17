# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

from datasets.utils.setup import setup_datasets
from datasets.utils.config import read_config
from model.model_factory import get_model
from inference.inference import eval_epoch
import os
import torch
from argparse import ArgumentParser
from torch.utils.data import ConcatDataset
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.models import VGG19_BN_Weights
from torch.utils.data import DataLoader
from utils.wandb_compat import wandb
import yaml
import sys
sys.path.append("./model/roma/")
from roma.models.encoders import *
from roma.models.matcher import *
from utils.dist_utils import gen_dir_name
from utils.dist_utils import ddp_print as dprint

do_batch_debug = False


def load_hyperparams(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Parameter file not found: {file_path}")
    with open(file_path, 'r') as file:
        hyperparams = yaml.safe_load(file)
    return hyperparams


def eval(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPU for training.")
    if 'WORLD_SIZE' not in os.environ:
        raise EnvironmentError(f"WORLD_SIZE is not set")

    dist.init_process_group(backend='nccl')
    gpus = int(os.environ['WORLD_SIZE'])
    # create model and move it to GPU with id rank
    rank = dist.get_rank()
    print(f"Start running DDP on rank {rank}")
    device_id = rank % torch.cuda.device_count()
    roma.LOCAL_RANK = device_id
    torch.cuda.set_device(device_id)

    run_name = gen_dir_name()
    if args.condition_name is not None:
        run_name = run_name+f"_{args.condition_name}"
    checkpoint_dir = os.path.join("./result_test/", run_name)

    hyperparams = load_hyperparams(args.param_file)
    if "batch_debug" in hyperparams:
        global do_batch_debug
        do_batch_debug = hyperparams["batch_debug"]

    num_workers = 4
    if "train_resolution" in hyperparams["model"]:
        resolution = hyperparams["model"]["train_resolution"]
        print(f"Set resolution={resolution} from yaml file.")
    else:
        resolution = args.train_resolution

    if "debug_gt_warp" in hyperparams["model"]:
        debug_gt_warp = hyperparams["model"]["debug_gt_warp"]
    else:
        debug_gt_warp = False

    if "completion" in hyperparams["model"]:
        completion = hyperparams["model"]["completion"]
    else:
        completion = False

    model = get_model(pretrained_backbone=VGG19_BN_Weights.DEFAULT,
                      resolution=resolution,
                      attenuate_cert=False,
                      amp=False, blending=hyperparams["model"]["blending"],
                      encoder_mode=hyperparams["model"]["encoder_mode"],
                      warp_method=hyperparams["model"]["warp"],
                      debug_gt_warp=debug_gt_warp,
                      completion=completion,
                      is_eval=True).to(device_id)

    # Opt-in inference options (off by default; the paper outputs are unchanged).
    model.export_warp = args.export_warp
    model.flow_upsample = args.flow_upsample
    if args.export_warp or args.flow_upsample != "area":
        print(f"export_warp={args.export_warp}, flow_upsample={args.flow_upsample}")

    std_dict = model.state_dict()
    for param_key in std_dict:
        if std_dict[param_key].dtype != torch.float32 and std_dict[param_key].dtype != torch.int64:
            print(type(param_key))
            print(param_key, std_dict[param_key].dtype)
    # Num steps
    global_step = 0
    batch_size = args.gpu_batch_size
    step_size = gpus*batch_size
    roma.STEP_SIZE = step_size

    # Data (not needed in demo mode, which reads image pairs listed in --demo_file)
    cfg = None
    datasets = None
    if args.demo_file is None:
        if not os.path.exists(args.dataset_config):
            raise FileNotFoundError(f"Dataset config file not found: {args.dataset_config}")
        cfg = read_config(args.dataset_config)
        datasets = setup_datasets(cfg.datasets, stack=False)[0]
    elif not os.path.exists(args.demo_file):
        raise FileNotFoundError(f"Demo file not found: {args.demo_file}")

    wandb_log = not args.dont_log_wandb
    wandb_configs = {"dataset": cfg, "model": hyperparams, "command": args}
    wandb_mode = "online" if wandb_log and rank == 0 else "disabled"
    wandb.init(project="StitchFormer", entity=args.wandb_entity,
               name=run_name, reinit=False, mode=wandb_mode,
               config=wandb_configs)

    if args.demo_file is None:
        test_sampler = torch.utils.data.distributed.DistributedSampler(
                            ConcatDataset(datasets["test"]),
                            num_replicas=dist.get_world_size(),
                            rank=dist.get_rank(),
                            shuffle=False,
                            )
        test_dataloader = DataLoader(dataset=ConcatDataset(datasets["test"]),
                                     batch_size=batch_size,
                                     # shuffle=True,
                                     sampler=test_sampler,
                                     num_workers=num_workers)
        demo_file = None
    else:
        test_dataloader = None
        checkpoint_dir += "_demo"
        demo_file = args.demo_file

    dprint(f"This test results is saved to {checkpoint_dir}.")
    if dist.get_rank() == 0 and not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    if args.resume is None:
        raise ValueError("No checkpoint specified. Use: --resume option")
    if not os.path.exists(args.resume):
        raise FileNotFoundError(f"Checkpoint not found: {args.resume}")

    if args.resume[-4:] == ".pth":
        print(f"Resume from {args.resume}")
        import gc
        states = torch.load(args.resume, map_location="cpu")
        state_dict = states["model"] if "model" in states else states
        # Strict loading: a silent key mismatch would produce an untrained model.
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded model weights from {args.resume}")
        del states, state_dict
        gc.collect()
        torch.cuda.empty_cache()
    else:
        assert False

    roma.GLOBAL_STEP = global_step
    ddp_model = DDP(model, device_ids=[
                    device_id], find_unused_parameters=True)

    eval_epoch(test_dataloader, ddp_model, checkpoint_dir, demo_file, test_model_cost=args.test_model_cost)


if __name__ == "__main__":
    os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"  # For BF16 computations
    os.environ["OMP_NUM_THREADS"] = "16"
    torch.backends.cuda.matmul.allow_tf32 = True  # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True  # allow tf32 on cudnn
    import roma
    parser = ArgumentParser()
    parser.add_argument("--only_test", action='store_true')
    parser.add_argument("--debug_mode", action='store_true')
    parser.add_argument("--test_model_cost", action='store_true')
    parser.add_argument("--dont_log_wandb", action='store_true')
    parser.add_argument("--train_resolution", default='medium')
    parser.add_argument("--gpu_batch_size", default=4, type=int)
    parser.add_argument("--wandb_entity", required=False)
    parser.add_argument("--param_file", default='./configs/model/default.yaml')
    parser.add_argument("--dataset_config", default='./configs/dataset/simis_only_city_easy_efficient_test.yaml')
    parser.add_argument("--resume", default=None)
    parser.add_argument("--condition_name", default=None)
    parser.add_argument("--demo_file", default=None)
    parser.add_argument("--export-warp", dest="export_warp", action="store_true",
                        help="Also save the dense warp (inverse map, coverage, warped certainty, "
                             "photometrically corrected target) per pair to fove-former-export/*.npz")
    parser.add_argument("--flow-upsample", dest="flow_upsample", default="area", choices=["area", "bicubic"],
                        help="Interpolation for upsampling the flow before forward warping "
                             "(area = paper setting)")

    args, _ = parser.parse_known_args()
    print(_)
    print(args)
    roma.DEBUG_MODE = args.debug_mode

    eval(args)
