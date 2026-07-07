"""
Main training script for GNN-MoE.

Single GPU / CPU:
    python train.py --dataset PACS --test_domain 0 --gnn_type GCN --no_distributed

Dual T4 (Kaggle) — automatic (spawns one process per GPU):
    python train.py --dataset PACS --test_domain 0 --gnn_type GCN

Dual T4 (Kaggle) — via torchrun:
    torchrun --nproc_per_node=2 train.py --dataset PACS --test_domain 0 --gnn_type GCN
"""

import os
import sys
import argparse
import time
import json
import csv
import torch
import torch.multiprocessing as mp
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler
from tqdm import tqdm

# Project imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.default import Config, ModelConfig, TrainConfig, DataConfig
from models.gnn_moe_model import GNNMoEModel
from data.datasets import DGDataset
from utils.losses import GNNMoELoss
from utils.metrics import AccuracyMeter, AverageMeter, ExpertUtilizationTracker
from utils.param_report import (
    expected_trainable_parameters,
    format_trainable_parameters,
    report_parameters,
    validate_paper_faithful_parameters,
)
from utils.distributed import (
    setup_distributed, cleanup_distributed, is_main_process, get_rank,
    barrier, all_reduce_sum, log_gpu_memory, is_torchrun_env,
    get_local_rank_from_env,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train GNN-MoE for Domain Generalization")

    # Dataset
    parser.add_argument("--dataset", type=str, default="OfficeHome",
                        choices=["PACS", "VLCS", "OfficeHome", "TerraIncognita", "DomainNet"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--test_domain", type=int, default=0)

    # Model
    parser.add_argument("--gnn_type", type=str, default="GCN",
                        choices=["GCN", "GAT", "SAGE"])
    parser.add_argument("--graph_type", type=str, default="full",
                        choices=["spatial", "radius", "full"])
    parser.add_argument("--radius", type=float, default=2.9)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--phm_dim", type=int, default=128)
    parser.add_argument("--phm_rule_scope", type=str, default="expert",
                        choices=["expert", "shared"],
                        help="PHM rule matrices per expert (paper 1.8M) or shared per layer")
    parser.add_argument("--expert_dropout", type=float, default=0.1,
                        help="Dropout on the expert update matrices H_i (Eq. 3)")
    # GNN router capacity / regularization (paper Table 5 ablations)
    parser.add_argument("--gnn_hidden_dim", type=int, default=128)
    parser.add_argument("--gnn_num_layers", type=int, default=1)
    parser.add_argument("--gnn_dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="GLOBAL batch size (paper: 32); divided across GPUs under DDP")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_classifier", type=float, default=None,
                        help="classifier head LR (defaults to --lr)")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--lambda_aux", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers per GPU process")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None,
                        help="path to checkpoint to resume from")

    # Performance / memory
    parser.add_argument("--no_amp", action="store_true",
                        help="disable FP16 mixed precision")
    parser.add_argument("--grad_checkpoint", action="store_true",
                        help="enable gradient checkpointing on the ViT path")
    parser.add_argument("--no_fused", action="store_true",
                        help="disable fused AdamW")
    parser.add_argument("--deterministic", action="store_true",
                        help="deterministic cudnn (slow; debugging only)")

    # Distributed
    parser.add_argument("--no_distributed", action="store_true",
                        help="force single-GPU / CPU training")
    parser.add_argument("--num_gpus", type=int, default=None,
                        help="number of GPUs (default: all visible)")
    parser.add_argument("--master_port", type=int, default=29500)

    # Output
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--log_interval", type=int, default=50)

    # Device (single-process fallback)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def build_config(args) -> Config:
    """Build Config from command line arguments."""
    model_cfg = ModelConfig(
        gnn_type=args.gnn_type,
        graph_type=args.graph_type,
        radius_threshold=args.radius,
        num_experts=args.num_experts,
        phm_dim=args.phm_dim,
        phm_rule_scope=args.phm_rule_scope,
        expert_dropout=args.expert_dropout,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_num_layers=args.gnn_num_layers,
        gnn_dropout=args.gnn_dropout,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_classifier=args.lr_classifier,
        weight_decay=args.weight_decay,
        lambda_aux=args.lambda_aux,
        num_workers=args.num_workers,
        amp=not args.no_amp,
        grad_checkpoint=args.grad_checkpoint,
        fused_optimizer=not args.no_fused,
        deterministic=args.deterministic,
        resume=args.resume,
        master_port=args.master_port,
        output_dir=args.output_dir,
        log_interval=args.log_interval,
    )
    data_cfg = DataConfig(
        data_dir=args.data_dir,
        dataset=args.dataset,
        test_domain=args.test_domain,
    )
    return Config(model=model_cfg, train=train_cfg, data=data_cfg)


def set_seed(seed: int, deterministic: bool = False):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic=True kills performance; keep cudnn.benchmark on for speed.
    cudnn.deterministic = deterministic
    cudnn.benchmark = not deterministic


def maybe_tqdm(iterable, **kwargs):
    """tqdm progress bar on the main process only."""
    if is_main_process():
        return tqdm(iterable, **kwargs)
    return iterable


def build_model_serialized(config, device, world_size):
    """
    Construct the model one rank at a time so concurrent processes do not race
    to download the open_clip backbone weights on first run.
    """
    model = None
    for r in range(world_size):
        if r == get_rank():
            model = GNNMoEModel(config).to(device)
        barrier()
    return model


def train_one_epoch(
    model, raw_model, train_loader, criterion, optimizer, scaler,
    device, epoch, use_amp, grad_clip, log_interval,
) -> dict:
    """Train for one epoch."""
    model.train()

    loss_meter = AverageMeter()
    task_loss_meter = AverageMeter()
    aux_loss_meter = AverageMeter()
    acc_meter = AccuracyMeter()
    expert_tracker = ExpertUtilizationTracker(raw_model.config.model.num_experts)

    start_time = time.time()
    pbar = maybe_tqdm(train_loader, desc=f"Epoch {epoch} [train]", leave=False)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward (mixed precision)
        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            all_routing_weights = outputs["all_routing_weights"]
            loss_dict = criterion(logits, labels, all_routing_weights)
            total_loss = loss_dict["total_loss"]

        # Backward with grad scaling
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.get_trainable_params(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        # Metrics (local to this rank; for live monitoring)
        batch_size = images.size(0)
        loss_meter.update(total_loss.item(), batch_size)
        task_loss_meter.update(loss_dict["task_loss"].item(), batch_size)
        aux_loss_meter.update(loss_dict["aux_loss"].item(), batch_size)
        acc_meter.update(logits.detach(), labels)
        if len(all_routing_weights) > 0:
            expert_tracker.update(all_routing_weights[0].detach())

        # One-time per-GPU memory log to confirm both T4s are active
        if epoch == 1 and batch_idx == 0:
            log_gpu_memory(get_rank(), step=0)

        if is_main_process() and (batch_idx + 1) % log_interval == 0:
            elapsed = time.time() - start_time
            print(
                f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                f"Loss: {loss_meter.avg:.4f} "
                f"(task: {task_loss_meter.avg:.4f}, aux: {aux_loss_meter.avg:.4f}) "
                f"Acc: {acc_meter.accuracy:.4f} "
                f"Time: {elapsed:.1f}s", flush=True
            )

    return {
        "loss": loss_meter.avg,
        "task_loss": task_loss_meter.avg,
        "aux_loss": aux_loss_meter.avg,
        "accuracy": acc_meter.accuracy,
        "expert_util": expert_tracker.summary(),
    }


@torch.no_grad()
def evaluate(model, data_loader, criterion, device, use_amp) -> dict:
    """Evaluate on a dataset, aggregating metrics across all ranks."""
    model.eval()

    loss_sum = torch.zeros(1, device=device)
    correct = torch.zeros(1, device=device)
    total = torch.zeros(1, device=device)

    for images, labels in maybe_tqdm(data_loader, desc="[eval]", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            loss_dict = criterion(logits, labels, outputs["all_routing_weights"])

        bs = labels.size(0)
        loss_sum += loss_dict["total_loss"].float() * bs
        correct += (logits.argmax(dim=-1) == labels).sum()
        total += bs

    # Exact global metrics: sum counts over all processes.
    all_reduce_sum(loss_sum)
    all_reduce_sum(correct)
    all_reduce_sum(total)
    n = total.item()
    return {
        "loss": (loss_sum.item() / n) if n > 0 else 0.0,
        "accuracy": (correct.item() / n) if n > 0 else 0.0,
    }


def save_checkpoint(path, epoch, raw_model, optimizer, scaler, best_val_acc,
                    val_acc, test_acc, args):
    """Save only trainable params (+ optimizer/scaler) on the main process."""
    trainable_names = {
        name for name, p in raw_model.named_parameters() if p.requires_grad
    }
    model_state = {
        k: v for k, v in raw_model.state_dict().items() if k in trainable_names
    }
    torch.save({
        "epoch": epoch,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_acc": best_val_acc,
        "val_accuracy": val_acc,
        "test_accuracy": test_acc,
        "config": vars(args),
    }, path)


def train_worker(local_rank: int, world_size: int, args):
    """Per-process training entry point (one process per GPU under DDP)."""
    distributed = world_size > 1
    if distributed:
        device = setup_distributed(local_rank, world_size, args.master_port)
    else:
        device = torch.device(args.device)

    try:
        set_seed(args.seed, deterministic=args.deterministic)
        config = build_config(args)
        use_amp = config.train.amp and device.type == "cuda"

        if is_main_process():
            print("=" * 60)
            print("GNN-MoE Training")
            print("=" * 60)
            print(f"Dataset: {args.dataset} | Test domain: {args.test_domain}")
            print(f"GNN: {args.gnn_type} | Graph: {args.graph_type} | Seed: {args.seed}")
            print(f"World size: {world_size} | Device: {device} | AMP: {use_amp} | "
                  f"GradCkpt: {config.train.grad_checkpoint}")
            print("=" * 60, flush=True)

        # Dataset + (distributed) dataloaders.
        # config.train.batch_size is the GLOBAL batch size (paper: 32); each
        # DDP rank loads batch_size / world_size samples per step.
        per_gpu_batch = max(1, config.train.batch_size // world_size)
        if is_main_process() and world_size > 1:
            print(f"Global batch {config.train.batch_size} -> "
                  f"{per_gpu_batch} per GPU x {world_size} GPUs", flush=True)

        dg_dataset = DGDataset(
            dataset_name=config.data.dataset,
            data_dir=config.data.data_dir,
            test_domain=config.data.test_domain,
            val_fraction=config.data.val_fraction,
            image_size=config.model.image_size,
            seed=args.seed,
        )
        train_loader, val_loader, test_loader = dg_dataset.get_dataloaders(
            batch_size=per_gpu_batch,
            num_workers=config.train.num_workers,
            distributed=distributed,
            rank=get_rank(),
            world_size=world_size,
            persistent_workers=config.train.persistent_workers,
            prefetch_factor=config.train.prefetch_factor,
        )

        # Model (serialized construction to avoid backbone download race)
        raw_model = build_model_serialized(config, device, world_size)
        if config.train.grad_checkpoint:
            raw_model.gradient_checkpointing_enable()
        validate_paper_faithful_parameters(
            raw_model,
            embed_dim=config.model.embed_dim,
            expected_trainable=expected_trainable_parameters(
                config.model, config.num_classes
            ),
        )
        if is_main_process():
            print(report_parameters(raw_model), flush=True)
            print(format_trainable_parameters(raw_model), flush=True)

        if distributed:
            # broadcast_buffers=False: the only buffers are the constant
            # FrozenLinear QKV clones (identical on every rank by
            # construction), so the default per-step ~40MB buffer broadcast
            # is pure overhead on the T4 pair.
            model = DDP(
                raw_model, device_ids=[local_rank],
                find_unused_parameters=False,
                broadcast_buffers=False,
                static_graph=config.train.grad_checkpoint,
            )
        else:
            model = raw_model

        # Optimizer (differential LR via param groups) + fused kernel on CUDA
        fused = config.train.fused_optimizer and device.type == "cuda"
        optimizer = AdamW(
            raw_model.get_trainable_param_groups(),
            lr=config.train.lr,
            weight_decay=config.train.weight_decay,
            betas=config.train.betas,
            fused=fused,
        )
        scaler = GradScaler("cuda", enabled=use_amp)
        criterion = GNNMoELoss(
            num_experts=config.model.num_experts,
            lambda_aux=config.train.lambda_aux,
        )

        # Output dir
        exp_name = (
            f"{config.data.dataset}_domain{config.data.test_domain}_"
            f"{config.model.gnn_type}_{config.model.graph_type}_seed{args.seed}"
        )
        exp_dir = os.path.join(config.train.output_dir, exp_name)
        if is_main_process():
            os.makedirs(exp_dir, exist_ok=True)
        ckpt_path = os.path.join(exp_dir, "best_model.pt")

        # Resume
        start_epoch = 1
        best_val_acc = 0.0
        if args.resume and os.path.isfile(args.resume):
            map_loc = {"cuda:0": f"cuda:{local_rank}"} if distributed else device
            ckpt = torch.load(args.resume, map_location=map_loc, weights_only=False)
            raw_model.load_state_dict(ckpt["model_state_dict"], strict=False)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_acc = ckpt.get("best_val_acc", 0.0)
            if is_main_process():
                print(f"Resumed from {args.resume} at epoch {start_epoch}", flush=True)

        # Training loop
        history = []
        for epoch in range(start_epoch, config.train.epochs + 1):
            if distributed:
                dg_dataset.train_sampler.set_epoch(epoch)
            if is_main_process():
                print(f"\n--- Epoch {epoch}/{config.train.epochs} ---", flush=True)

            train_metrics = train_one_epoch(
                model, raw_model, train_loader, criterion, optimizer, scaler,
                device, epoch, use_amp, config.train.grad_clip,
                config.train.log_interval,
            )
            val_metrics = evaluate(model, val_loader, criterion, device, use_amp)
            test_metrics = evaluate(model, test_loader, criterion, device, use_amp)

            if is_main_process():
                print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                      f"Acc: {train_metrics['accuracy']:.4f}")
                print(f"  {train_metrics['expert_util']}")
                print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                      f"Acc: {val_metrics['accuracy']:.4f}")
                print(f"  Test  - Loss: {test_metrics['loss']:.4f}, "
                      f"Acc: {test_metrics['accuracy']:.4f}", flush=True)

            # Save best (rank 0 only)
            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                if is_main_process() and config.train.save_checkpoints:
                    save_checkpoint(
                        ckpt_path, epoch, raw_model, optimizer, scaler,
                        best_val_acc, val_metrics["accuracy"],
                        test_metrics["accuracy"], args,
                    )
                    print(f"  * Saved best model (val_acc={best_val_acc:.4f})", flush=True)
            barrier()

            history.append({
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "test": test_metrics,
            })

        # Final results + logs (rank 0)
        if is_main_process():
            print("\n" + "=" * 60)
            print("Training Complete!")
            print(f"Best Val Accuracy: {best_val_acc:.4f}")
            if config.train.save_checkpoints and os.path.isfile(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                print(f"Best Test Accuracy (at best val): {ckpt['test_accuracy']:.4f}")
            _write_logs(exp_dir, history)

    finally:
        cleanup_distributed()


def _write_logs(exp_dir, history):
    """Write history.json + history.csv (scalar metrics only)."""
    clean_history = []
    for h in history:
        clean = {"epoch": h["epoch"]}
        for split in ["train", "val", "test"]:
            clean[split] = {
                k: v for k, v in h[split].items()
                if isinstance(v, (int, float, str))
            }
        clean_history.append(clean)

    json_path = os.path.join(exp_dir, "history.json")
    with open(json_path, "w") as f:
        json.dump(clean_history, f, indent=2)

    csv_path = os.path.join(exp_dir, "history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch",
                         "train_loss", "train_acc",
                         "val_loss", "val_acc",
                         "test_loss", "test_acc"])
        for h in history:
            writer.writerow([
                h["epoch"],
                f"{h['train']['loss']:.6f}", f"{h['train']['accuracy']:.6f}",
                f"{h['val']['loss']:.6f}", f"{h['val']['accuracy']:.6f}",
                f"{h['test']['loss']:.6f}", f"{h['test']['accuracy']:.6f}",
            ])
    print(f"Logs saved to {json_path} and {csv_path}", flush=True)


def main():
    args = parse_args()

    n_gpus = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()

    if is_torchrun_env():
        # Launched by torchrun: this process is already one worker.
        world_size = int(os.environ["WORLD_SIZE"])
        train_worker(get_local_rank_from_env(), world_size, args)
        return

    use_distributed = (
        (not args.no_distributed) and torch.cuda.is_available() and n_gpus >= 2
    )

    if use_distributed:
        # Spawn one process per GPU.
        mp.spawn(train_worker, nprocs=n_gpus, args=(n_gpus, args))
    else:
        if (not args.no_distributed) and torch.cuda.device_count() < 2:
            print("[warn] Fewer than 2 GPUs available — running single-process. "
                  "Use --no_distributed to silence this.", flush=True)
        train_worker(0, 1, args)


if __name__ == "__main__":
    main()
