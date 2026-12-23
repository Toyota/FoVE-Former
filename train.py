# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

from datasets.utils.setup import setup_datasets
from datasets.utils.config import read_config
from model.model_factory import get_model
from model.loss.loss import StitchFormerLoss
from training.trainer import train_epoch, do_batch_debug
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
from collections import OrderedDict
import sys
sys.path.append("./model/roma/")
from roma.checkpointing import CheckPoint
from roma.models.encoders import *
from roma.models.matcher import *
from utils.dist_utils import gen_dir_name
from utils.dist_utils import ddp_print as dprint


def load_hyperparams(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Parameter file not found: {file_path}")
    with open(file_path, 'r') as file:
        hyperparams = yaml.safe_load(file)
    return hyperparams


def train(args):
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

    if args.use_timestamp:
        run_name = gen_dir_name()
        if args.condition_name is not None:
            run_name = run_name+f"_{args.condition_name}"
    else:
        if args.condition_name is not None:
            run_name = args.condition_name
        else:
            run_name = "checkpoint"
    checkpoint_dir = os.path.join("./result/", run_name)
    dprint(f"This training results is saved to {checkpoint_dir}.")
    if dist.get_rank() == 0 and not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    hyperparams = load_hyperparams(args.param_file)
    if "batch_debug" in hyperparams:
        global do_batch_debug
        do_batch_debug = hyperparams["batch_debug"]

    num_workers = hyperparams["training"]["num_workers"]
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
                      warp_method=hyperparams["model"]["warp"],
                      encoder_mode=hyperparams["model"]["encoder_mode"],
                      debug_gt_warp=debug_gt_warp,
                      completion=completion,
                      is_eval=False).to(device_id)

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

    num_samples = hyperparams["training"]["num_samples"]
    N = (batch_size * num_samples)  # 250k steps of batch size 32
    # checkpoint every
    k = 25000 // roma.STEP_SIZE

    # Data
    if not os.path.exists(args.dataset_config):
        raise FileNotFoundError(f"Dataset config file not found: {args.dataset_config}")
    cfg = read_config(args.dataset_config)
    datasets = setup_datasets(cfg.datasets, stack=False)[0]

    wandb_log = not args.dont_log_wandb
    wandb_configs = {"dataset": cfg, "model": hyperparams, "command": args}
    wandb_mode = "online" if wandb_log and rank == 0 else "disabled"
    wandb.init(project="StitchFormer", entity=args.wandb_entity,
               name=run_name, reinit=False, mode=wandb_mode,
               config=wandb_configs)

    train_sampler = torch.utils.data.distributed.DistributedSampler(
        ConcatDataset(datasets["train"]),
        num_replicas=dist.get_world_size(),
        rank=dist.get_rank(),
        shuffle=True,
    )
    train_dataloader = DataLoader(dataset=ConcatDataset(datasets["train"]),
                                  batch_size=batch_size,
                                  sampler=train_sampler,
                                  num_workers=num_workers)

    val_sampler = torch.utils.data.distributed.DistributedSampler(
        ConcatDataset(datasets["val"]),
        num_replicas=dist.get_world_size(),
        rank=dist.get_rank(),
        shuffle=False,
    )
    val_dataloader = DataLoader(dataset=ConcatDataset(datasets["val"]),
                                batch_size=batch_size,

                                sampler=val_sampler,
                                num_workers=num_workers)

    # Loss and optimizer
    # Load loss config from YAML
    loss_config = {
        "ce_weight": hyperparams["loss_config"]["ce_weight"],
        "local_dist": hyperparams["loss_config"]["local_dist"],
        "local_largest_scale": hyperparams["loss_config"]["local_largest_scale"],
        "alpha": hyperparams["loss_config"]["alpha"],
        "c": hyperparams["loss_config"]["c"],
        "blending": hyperparams["model"]["blending"],
        "inpaint": completion
    }
    
    # Add model-specific loss weights
    if "w_interm_loss" in hyperparams["model"]:
        loss_config["w_interm_loss"] = hyperparams["model"]["w_interm_loss"]
    if "w_completion_loss" in hyperparams["model"]:
        loss_config["w_completion_loss"] = hyperparams["model"]["w_completion_loss"]
    if "op_warp_prioritize" in hyperparams["model"]:
        loss_config["op_warp_proritize"] = hyperparams["model"]["op_warp_prioritize"]

    stitchformer_loss = StitchFormerLoss(**loss_config)

    if not hyperparams["model"]["blending"]:
        parameters = [
            {"params": model.encoder.parameters(),
             "lr": eval(hyperparams["lr"]["encoder"], {"step_size": roma.STEP_SIZE})},
            {"params": model.align_decoder.parameters(),
             "lr": eval(hyperparams["lr"]["align_decoder"], {"step_size": roma.STEP_SIZE})},
        ]
    elif not completion:
        print("===== [2nd stage] Learning blending module =====")
        parameters = [
            {"params": model.blend_decoder.parameters(),
             "lr": eval(hyperparams["lr"]["blend_decoder"], {"step_size": roma.STEP_SIZE})},
        ]
        for param in model.encoder.parameters():
            param.requires_grad = False
        for param in model.align_decoder.parameters():
            param.requires_grad = False
    else:
        print("===== [3rd stage] Learning completion module =====")
        parameters = [
            {"params": model.blend_refiner.parameters(),
             # reference from restormer
             "lr": eval(hyperparams["lr"]["blend_refiner"])},
        ]
        for param in model.encoder.parameters():
            param.requires_grad = False
        for param in model.align_decoder.parameters():
            param.requires_grad = False
        for param in model.blend_decoder.parameters():
            param.requires_grad = False

    optimizer = torch.optim.AdamW(parameters, weight_decay=0.01)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[(9*N/roma.STEP_SIZE)//10])

    checkpointer = CheckPoint(checkpoint_dir)
    if args.resume is not None:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        if args.resume[-4:] == ".pth":
            print(f"Resume from {args.resume}")
            import gc
            states = torch.load(args.resume)
            if "model" in states:
                if "best_city_easy_epoch35" in args.resume:
                    new_state_dict = OrderedDict()
                    for k, v in states["model"].items():
                        if "blend_decoder" not in k:
                            new_state_dict[k] = v
                    model.load_state_dict(new_state_dict, strict=False)
                    del new_state_dict
                else:
                    model.load_state_dict(states["model"], strict=False)

            if "n" in states:
                global_step = states["n"] if states["n"] else roma.GLOBAL_STEP
            if "optimizer" in states:
                try:
                    optimizer.load_state_dict(states["optimizer"])
                except Exception as e:
                    print(f"Failed to load states for optimizer, with error {e}")
            if "lr_scheduler" in states:
                lr_scheduler.load_state_dict(states["lr_scheduler"])
            print(f"Loaded states {list(states.keys())}, at step {global_step}")
            del states
            gc.collect()
            torch.cuda.empty_cache()
        elif args.resume is not None:
            print(f"Resume from {args.resume}")
            load_checkpointer = CheckPoint(args.resume)
            model, optimizer, lr_scheduler, global_step = load_checkpointer.load(
                model, optimizer, lr_scheduler, global_step)
        else:
            assert False

    roma.GLOBAL_STEP = global_step
    ddp_model = DDP(model, device_ids=[
                    device_id], find_unused_parameters=True)
    grad_scaler = torch.cuda.amp.GradScaler(growth_interval=4096)
    grad_clip_norm = 0.01

    torch.set_grad_enabled(True)

    end_epoch = hyperparams["training"]["end_epoch"]
    checkpoint_interval = hyperparams["training"]["checkpoint_interval"]
    image_save_interval = hyperparams["training"]["image_save_interval"]
    for i in range(1, end_epoch+1):
        train_epoch(train_dataloader, val_dataloader, ddp_model, stitchformer_loss, optimizer, lr_scheduler,
                    grad_scaler, checkpointer, checkpoint_dir, grad_clip_norm, epoch=i,
                    checkpoint_interval=checkpoint_interval, image_save_interval=image_save_interval)


if __name__ == "__main__":
    os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"  # For BF16 computations
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = "16"
    torch.backends.cuda.matmul.allow_tf32 = True  # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True  # allow tf32 on cudnn
    import roma
    parser = ArgumentParser()
    parser.add_argument("--only_test", action='store_true')
    parser.add_argument("--debug_mode", action='store_true')
    parser.add_argument("--dont_log_wandb", action='store_true')
    parser.add_argument("--train_resolution", default='medium')
    parser.add_argument("--gpu_batch_size", default=4, type=int)
    parser.add_argument("--wandb_entity", required=False)
    parser.add_argument("--param_file", default='./configs/model/default.yaml')
    parser.add_argument("--dataset_config", default='./configs/dataset/simis_only_city_easy_efficient.yaml')
    parser.add_argument("--resume", default=None)
    parser.add_argument("--condition_name", default=None)
    parser.add_argument("--use_timestamp", action='store_true')

    args, _ = parser.parse_known_args()
    print(args)
    roma.DEBUG_MODE = args.debug_mode

    train(args)
