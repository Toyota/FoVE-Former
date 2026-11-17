# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import time
import torch
import torch.distributed as dist
from datetime import datetime, timezone, timedelta


def synchronize_timestamp():
    timestamp = int(time.time())
    timestamp_tensor = torch.tensor(timestamp).cuda()
    dist.broadcast(timestamp_tensor, src=0)
    synchronized_timestamp = timestamp_tensor.item()
    del timestamp_tensor
    return synchronized_timestamp


def gen_dir_name():
    synchronized_timestamp = synchronize_timestamp()
    utc_datetime = datetime.utcfromtimestamp(synchronized_timestamp)
    jst_timezone = timezone(timedelta(hours=9))
    jst_datetime = utc_datetime.replace(tzinfo=timezone.utc).astimezone(jst_timezone)
    directory_name = jst_datetime.strftime("%Y-%m-%d_%H%M%S")

    return directory_name


def ddp_print(x, rank=0):
    if dist.get_rank() == 0:
        print(x)
