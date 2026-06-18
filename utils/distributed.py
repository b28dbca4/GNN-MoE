"""
Distributed (multi-GPU) utilities for GNN-MoE.

Targets Kaggle 2x T4. Supports two launch styles (see train.py):
  1. torchrun --nproc_per_node=2 train.py ...   (env vars RANK/WORLD_SIZE/LOCAL_RANK set)
  2. python train.py ...                          (falls back to torch.multiprocessing.spawn)

All helpers degrade gracefully to single-process / single-GPU when distributed
is not initialized, so the same code path works with --no_distributed.
"""

import os
import torch
import torch.distributed as dist


# ============================================================
# Environment detection
# ============================================================

def is_torchrun_env() -> bool:
    """True if launched via torchrun / torch.distributed (env vars present)."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def get_local_rank_from_env() -> int:
    """LOCAL_RANK set by torchrun; defaults to 0."""
    return int(os.environ.get("LOCAL_RANK", 0))


# ============================================================
# Setup / teardown
# ============================================================

def setup_distributed(rank: int, world_size: int, master_port: int = 29500) -> torch.device:
    """
    Initialize the default process group with the NCCL backend.

    Works for both launch styles:
      - torchrun: env vars already define rank/world_size/local_rank; we honor them.
      - mp.spawn: we receive rank/world_size and set MASTER_ADDR/PORT ourselves.

    Args:
        rank: global rank of this process (== local_rank on a single node).
        world_size: total number of processes.
        master_port: rendezvous port for the mp.spawn path.

    Returns:
        torch.device for this process (cuda:local_rank).
    """
    if is_torchrun_env():
        # torchrun already populated the environment.
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = get_local_rank_from_env()
    else:
        # mp.spawn path: single node, local_rank == rank.
        local_rank = rank
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", str(master_port))
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def cleanup_distributed():
    """Destroy the process group if it was initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ============================================================
# Rank helpers (safe when not distributed)
# ============================================================

def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if is_dist_avail_and_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    if is_dist_avail_and_initialized():
        return dist.get_world_size()
    return 1


def is_main_process() -> bool:
    """rank == 0 (or single process). Use to guard logging/checkpointing."""
    return get_rank() == 0


def barrier():
    """Synchronize all processes (no-op when not distributed)."""
    if is_dist_avail_and_initialized():
        if torch.cuda.is_available():
            try:
                dist.barrier(device_ids=[torch.cuda.current_device()])
                return
            except TypeError:
                pass
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """
    Sum a tensor across all processes (in place) and return it.

    Used to aggregate (correct, total) counts so global metrics are exact.
    No-op when not distributed.
    """
    if is_dist_avail_and_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


# ============================================================
# Memory profiling (prompt Step 2b)
# ============================================================

def log_gpu_memory(rank: int, step):
    """Print allocated / reserved GPU memory for this rank."""
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated(rank) / 1e9
    reserved = torch.cuda.memory_reserved(rank) / 1e9
    print(f"[GPU {rank}] step={step} alloc={alloc:.2f}GB reserved={reserved:.2f}GB", flush=True)
