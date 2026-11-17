# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import os
import torch
import torch.distributed as dist
from torchvision.transforms import ToPILImage
from PIL import Image
from tqdm import tqdm
from utils.wandb_compat import wandb
from collections import defaultdict
import random
from roma.train.train import log_param_statistics
import roma
from training.validator import calc_metrics
from utils.dist_utils import ddp_print as dprint

do_batch_debug = False


def save_image(save_dir, images, gts, inputs=[], state="latest", prefix="output"):
    rank = dist.get_rank()
    wandb_imgs = []
    _save_dir = os.path.join(save_dir, "image")
    os.makedirs(_save_dir, exist_ok=True)

    for b in range(images.size(0)):
        # Get tensor for each batch
        image_tensor_b = images[b]
        gt_b = gts[b]

        # Convert tensor to image
        image = ToPILImage()(image_tensor_b.cpu().detach().clamp_(0, 1))
        width, height = image.size
        image = image.resize((width // 2, height // 2))
        gt = ToPILImage()(gt_b.cpu().detach().clamp_(0, 1)).resize((width // 2, height // 2))

        if len(inputs) == 0:
            result = Image.new("RGB", (width // 2, height))
            result.paste(image, (0, 0))
            result.paste(gt, (0, height))
        else:
            result = Image.new("RGB", (width, height))
            img_ref = ToPILImage()(inputs[0][b].cpu().detach().clamp_(0, 1)).resize((width // 2, height // 2))
            img_trg = ToPILImage()(inputs[1][b].cpu().detach().clamp_(0, 1)).resize((width // 2, height // 2))
            result.paste(img_ref, (0, 0))
            result.paste(img_trg, (0, height // 2))
            result.paste(image, (width // 2, 0))
            result.paste(gt, (width // 2, height // 2))

        # Save image as JPEG
        path = os.path.join(_save_dir, f'{state}_{prefix}_{rank}_{b}.jpg')
        result.save(path)
        result = result.resize((width//2, height//2))
        wnb_img = wandb.Image(result, caption=f'{prefix}_{rank}_{b}.jpg')
        wandb_imgs.append(wnb_img)
    wandb.log({f"{prefix}_{rank}_{b}": wandb_imgs}, step=roma.GLOBAL_STEP)


def to_cuda(batch):
    batch["rgb"][(0, 1)] = batch["rgb"][(0, 1)].cuda()
    batch["rgb"][(0, 0)] = batch["rgb"][(0, 0)].cuda()

    return batch


def train_step(train_batch, model, objective, optimizer, grad_scaler, grad_clip_norm=1.,
               save_dir=None, **kwargs):
    optimizer.zero_grad()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        out = model(train_batch)
        loss = objective(out, train_batch)
    grad_scaler.scale(loss).backward()
    grad_scaler.unscale_(optimizer)

    log_param_statistics(model.named_parameters())
    # what should max norm be?
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    grad_scaler.step(optimizer)
    grad_scaler.update()
    wandb.log({"grad_scale": grad_scaler._scale.item()}, step=roma.GLOBAL_STEP)
    if grad_scaler._scale < 1.:
        grad_scaler._scale = torch.tensor(1.).to(grad_scaler._scale)
    roma.GLOBAL_STEP = roma.GLOBAL_STEP + roma.STEP_SIZE  # increment global step
    return {"train_out": out, "train_loss": loss.item()}


def train_epoch(
    dataloader=None,
    val_dataloader=None,
    model=None,
    objective=None,
    optimizer=None,
    lr_scheduler=None,
    grad_scaler=None,
    checkpointer=None,
    save_dir=None,
    grad_clip_norm=None,
    epoch=None,
    checkpoint_interval=2000,
    image_save_interval=500,
):

    ref_img_mask = objective.ref_img_mask.cpu()
    model.train(True)
    dprint(f"At epoch {epoch}")
    if do_batch_debug:
        print("Fix batch data!!!!")
        debug_batch = None

    for batch in tqdm(dataloader, mininterval=5.0, disable=not (dist.get_rank() == 0)):
        batch = to_cuda(batch)
        if do_batch_debug and debug_batch is None:
            debug_batch = batch
        elif do_batch_debug:
            del batch
            batch = debug_batch

        train_result = train_step(
            train_batch=batch, model=model, objective=objective, optimizer=optimizer,
            grad_scaler=grad_scaler, save_dir=save_dir, grad_clip_norm=grad_clip_norm
        )
        if (roma.GLOBAL_STEP // roma.STEP_SIZE) % image_save_interval == 0:
            b = batch["valid_gt"][(0, 2)][(0, 1)]["raw"].shape[0]
            img_ref = batch["rgb"][(0, 0)].cpu()
            img_trg = batch["rgb"][(0, 1)].cpu()
            inputs = [img_ref, img_trg]

            warp_mask_w_ref = batch["valid_gt"][(0, 2)][(0, 1)]["raw"][:, None].expand(
                b, 3, -1, -1) + ref_img_mask.repeat(b, 1, 1, 1)
            warp_mask_w_ref = torch.clamp(warp_mask_w_ref, max=1)
            img_w_mask = batch["rgb"][(0, 2)].cpu() * warp_mask_w_ref
            save_image(save_dir, train_result["train_out"]["intermidate"]["op_img"],
                       img_w_mask, inputs=inputs, state="latest", prefix=f"op_img_rank{dist.get_rank()}")
            save_image(save_dir, train_result["train_out"]["intermidate"]["op_certainty"],
                       warp_mask_w_ref, inputs=inputs, state="latest", prefix=f"op_crt_rank{dist.get_rank()}")

            if train_result["train_out"]["completion"]["completion_img"] is not None:
                warp_mask_w_ref = batch["valid_gt"][(0, 2)][(0, 1)]["convex"][:, None].expand(
                    b, 3, -1, -1) + ref_img_mask.repeat(b, 1, 1, 1)
                warp_mask_w_ref = torch.clamp(warp_mask_w_ref, max=1)
                img_w_mask = batch["rgb"][(0, 2)].cpu() * warp_mask_w_ref
                save_image(save_dir, train_result["train_out"]["completion"]["completion_img"],
                           img_w_mask, inputs=inputs, state="latest",
                           prefix=f"completion_op_img_rank{dist.get_rank()}")

            if dist.get_rank() == 0:
                checkpointer.save(model, optimizer, lr_scheduler, roma.GLOBAL_STEP)

        if (roma.GLOBAL_STEP // roma.STEP_SIZE) % checkpoint_interval == 0:
            _iter = roma.GLOBAL_STEP // roma.STEP_SIZE
            b = batch["valid_gt"][(0, 2)][(0, 1)]["raw"].shape[0]
            img_ref = batch["rgb"][(0, 0)].cpu()
            img_trg = batch["rgb"][(0, 1)].cpu()
            inputs = [img_ref, img_trg]

            warp_mask_w_ref = batch["valid_gt"][(0, 2)][(0, 1)]["raw"][:, None].expand(
                b, 3, -1, -1) + ref_img_mask.repeat(b, 1, 1, 1)
            warp_mask_w_ref = torch.clamp(warp_mask_w_ref, max=1)
            img_w_mask = batch["rgb"][(0, 2)].cpu() * warp_mask_w_ref
            save_image(save_dir, train_result["train_out"]["intermidate"]["op_img"],
                       img_w_mask, inputs=inputs, state=f"iter_{_iter}", prefix=f"op_img_rank{dist.get_rank()}")
            save_image(save_dir, train_result["train_out"]["intermidate"]["op_certainty"],
                       warp_mask_w_ref, inputs=inputs, state="latest", prefix=f"op_crt_rank{dist.get_rank()}")

            if train_result["train_out"]["completion"]["completion_img"] is not None:
                warp_mask_w_ref = batch["valid_gt"][(0, 2)][(0, 1)]["convex"][:, None].expand(
                    b, 3, -1, -1) + ref_img_mask.repeat(b, 1, 1, 1)
                warp_mask_w_ref = torch.clamp(warp_mask_w_ref, max=1)
                img_w_mask = batch["rgb"][(0, 2)].cpu() * warp_mask_w_ref
                save_image(save_dir, train_result["train_out"]["completion"]["completion_img"],
                           img_w_mask, inputs=inputs, state=f"iter_{_iter}",
                           prefix=f"completion_op_img_rank{dist.get_rank()}")

            if dist.get_rank() == 0:
                checkpointer.save(model, optimizer, lr_scheduler, roma.GLOBAL_STEP, fname=f"iter_{_iter}.pth")
                lr_scheduler.step()

    # ====== Validation ======
    results = []
    model.eval()
    print(
        f"Validation (iter={(roma.GLOBAL_STEP // roma.STEP_SIZE)}, epoch={epoch})")
    i = 0

    sample_i = random.randint(0, len(val_dataloader)-1)
    for i, batch in enumerate(tqdm(val_dataloader, mininterval=5.0)):
        batch = to_cuda(batch)
        with torch.no_grad():
            val_result = model(batch)
            results.append(calc_metrics(batch, val_result, ref_img_mask))
        if sample_i == i:
            _batch = batch
            _result = val_result

    if '_batch' in locals() and dist.get_rank() % 2 == 1:
        b = _batch["valid_gt"][(0, 2)][(0, 1)]["raw"].shape[0]
        img_ref = _batch["rgb"][(0, 0)].cpu()
        img_trg = _batch["rgb"][(0, 1)].cpu()
        inputs = [img_ref, img_trg]

        warp_mask_w_ref = _batch["valid_gt"][(0, 2)][(0, 1)]["raw"][:, None].expand(
            b, 3, -1, -1) + ref_img_mask.repeat(b, 1, 1, 1)
        warp_mask_w_ref = torch.clamp(warp_mask_w_ref, max=1)
        img_w_mask = _batch["rgb"][(0, 2)].cpu() * warp_mask_w_ref
        save_image(save_dir, _result["intermidate"]["op_img"],
                   img_w_mask, inputs=inputs, state=f"val_epoch{epoch}_id{sample_i}",
                   prefix=f"op_img_rank{dist.get_rank()}")
        save_image(save_dir, _result["intermidate"]["op_certainty"],
                   warp_mask_w_ref, inputs=inputs, state=f"val_epoch{epoch}_id{sample_i}",
                   prefix=f"op_crt_rank{dist.get_rank()}")

        if _result["completion"]["completion_img"] is not None:
            warp_mask_w_ref = _batch["valid_gt"][(0, 2)][(0, 1)]["convex"][:, None].expand(
                b, 3, -1, -1) + ref_img_mask.repeat(b, 1, 1, 1)
            warp_mask_w_ref = torch.clamp(warp_mask_w_ref, max=1)
            img_w_mask = _batch["rgb"][(0, 2)].cpu() * warp_mask_w_ref
            save_image(save_dir, _result["completion"]["completion_img"],
                       img_w_mask, inputs=inputs, state=f"val_epoch{epoch}_id{sample_i}",
                       prefix=f"completion_op_img_rank{dist.get_rank()}")

    merged_dict = defaultdict(list)
    for d in results:
        for key, value in d.items():
            merged_dict[key].append(value)

    for key, values in merged_dict.items():
        if len(values) > 0:
            average = sum(values) / len(values)
            merged_dict[key] = average

    wandb.log(merged_dict, step=roma.GLOBAL_STEP)

    return {
        "model": model,
        "optimizer": optimizer,
        "lr_scheduler": lr_scheduler,
        "epoch": epoch,
    }
