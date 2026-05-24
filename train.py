"""
Main training script for GNN-MoE.

Usage:
    python train.py --dataset OfficeHome --test_domain 0 --gnn_type GCN
    python train.py --dataset PACS --test_domain 2 --gnn_type GAT --seed 42
"""

import os
import sys
import argparse
import time
import json
import torch
import torch.nn as nn
from torch.optim import AdamW

# Project imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.default import Config, ModelConfig, TrainConfig, DataConfig
from models.gnn_moe_model import GNNMoEModel
from data.datasets import DGDataset
from utils.losses import GNNMoELoss
from utils.metrics import AccuracyMeter, AverageMeter, ExpertUtilizationTracker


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
    parser.add_argument("--graph_type", type=str, default="radius",
                        choices=["spatial", "radius", "full"])
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--phm_dim", type=int, default=128)

    # Training
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--lambda_aux", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)

    # Output
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--log_interval", type=int, default=50)

    # Device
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
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_aux=args.lambda_aux,
        output_dir=args.output_dir,
        log_interval=args.log_interval,
    )
    data_cfg = DataConfig(
        data_dir=args.data_dir,
        dataset=args.dataset,
        test_domain=args.test_domain,
    )
    return Config(model=model_cfg, train=train_cfg, data=data_cfg)


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: GNNMoEModel,
    train_loader,
    criterion: GNNMoELoss,
    optimizer: AdamW,
    device: torch.device,
    epoch: int,
    log_interval: int = 50,
) -> dict:
    """Train for one epoch."""
    model.train()

    loss_meter = AverageMeter()
    task_loss_meter = AverageMeter()
    aux_loss_meter = AverageMeter()
    acc_meter = AccuracyMeter()
    expert_tracker = ExpertUtilizationTracker(model.config.model.num_experts)

    start_time = time.time()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # Forward
        outputs = model(images)
        logits = outputs["logits"]
        all_routing_logits = outputs["all_routing_logits"]

        # Loss
        loss_dict = criterion(logits, labels, all_routing_logits)
        total_loss = loss_dict["total_loss"]

        # Backward
        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.get_trainable_params(), max_norm=1.0)

        optimizer.step()

        # Metrics
        batch_size = images.size(0)
        loss_meter.update(total_loss.item(), batch_size)
        task_loss_meter.update(loss_dict["task_loss"].item(), batch_size)
        aux_loss_meter.update(loss_dict["aux_loss"].item(), batch_size)
        acc_meter.update(logits.detach(), labels)

        # Expert utilization
        if len(all_routing_logits) > 0:
            expert_tracker.update(all_routing_logits[0].detach())

        # Logging
        if (batch_idx + 1) % log_interval == 0:
            elapsed = time.time() - start_time
            print(
                f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                f"Loss: {loss_meter.avg:.4f} "
                f"(task: {task_loss_meter.avg:.4f}, aux: {aux_loss_meter.avg:.4f}) "
                f"Acc: {acc_meter.accuracy:.4f} "
                f"Time: {elapsed:.1f}s"
            )

    return {
        "loss": loss_meter.avg,
        "task_loss": task_loss_meter.avg,
        "aux_loss": aux_loss_meter.avg,
        "accuracy": acc_meter.accuracy,
        "expert_util": expert_tracker.summary(),
    }


@torch.no_grad()
def evaluate(
    model: GNNMoEModel,
    data_loader,
    criterion: GNNMoELoss,
    device: torch.device,
) -> dict:
    """Evaluate on a dataset."""
    model.eval()

    loss_meter = AverageMeter()
    acc_meter = AccuracyMeter()

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        logits = outputs["logits"]
        all_routing_logits = outputs["all_routing_logits"]

        loss_dict = criterion(logits, labels, all_routing_logits)

        batch_size = images.size(0)
        loss_meter.update(loss_dict["total_loss"].item(), batch_size)
        acc_meter.update(logits, labels)

    return {
        "loss": loss_meter.avg,
        "accuracy": acc_meter.accuracy,
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    print("=" * 60)
    print("GNN-MoE Training")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Test domain: {args.test_domain}")
    print(f"GNN type: {args.gnn_type}")
    print(f"Graph type: {args.graph_type}")
    print(f"Seed: {args.seed}")
    print(f"Device: {args.device}")
    print("=" * 60)

    # Config
    config = build_config(args)
    device = torch.device(args.device)

    # Dataset
    dg_dataset = DGDataset(
        dataset_name=config.data.dataset,
        data_dir=config.data.data_dir,
        test_domain=config.data.test_domain,
        val_fraction=config.data.val_fraction,
        image_size=config.model.image_size,
        seed=args.seed,
    )
    train_loader, val_loader, test_loader = dg_dataset.get_dataloaders(
        batch_size=config.train.batch_size,
        num_workers=config.train.num_workers,
    )

    # Model
    model = GNNMoEModel(config).to(device)

    # Optimizer (only trainable params)
    optimizer = AdamW(
        model.get_trainable_params(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        betas=config.train.betas,
    )

    # Loss
    criterion = GNNMoELoss(
        num_experts=config.model.num_experts,
        lambda_aux=config.train.lambda_aux,
    )

    # Output directory
    exp_name = (
        f"{config.data.dataset}_domain{config.data.test_domain}_"
        f"{config.model.gnn_type}_{config.model.graph_type}_seed{args.seed}"
    )
    exp_dir = os.path.join(config.train.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Training loop
    best_val_acc = 0.0
    history = []

    for epoch in range(1, config.train.epochs + 1):
        print(f"\n--- Epoch {epoch}/{config.train.epochs} ---")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch, config.train.log_interval,
        )
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}")
        print(f"  {train_metrics['expert_util']}")

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}")

        # Test
        test_metrics = evaluate(model, test_loader, criterion, device)
        print(f"  Test  - Loss: {test_metrics['loss']:.4f}, "
              f"Acc: {test_metrics['accuracy']:.4f}")

        # Save best model (by validation accuracy)
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            if config.train.save_checkpoints:
                ckpt_path = os.path.join(exp_dir, "best_model.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": {
                        k: v for k, v in model.state_dict().items()
                        if v.requires_grad or "moe_layers" in k or "classifier" in k
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_metrics["accuracy"],
                    "test_accuracy": test_metrics["accuracy"],
                    "config": vars(args),
                }, ckpt_path)
                print(f"  * Saved best model (val_acc={best_val_acc:.4f})")

        # History
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        })

    # Final results
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best Val Accuracy: {best_val_acc:.4f}")

    # Load best model for final test
    if config.train.save_checkpoints:
        ckpt = torch.load(os.path.join(exp_dir, "best_model.pt"), weights_only=False)
        print(f"Best Test Accuracy (at best val): {ckpt['test_accuracy']:.4f}")

    # Save history
    history_path = os.path.join(exp_dir, "history.json")
    with open(history_path, "w") as f:
        # Convert non-serializable values
        clean_history = []
        for h in history:
            clean = {"epoch": h["epoch"]}
            for split in ["train", "val", "test"]:
                clean[split] = {
                    k: v for k, v in h[split].items()
                    if isinstance(v, (int, float, str))
                }
            clean_history.append(clean)
        json.dump(clean_history, f, indent=2)
    print(f"History saved to {history_path}")

    return best_val_acc


if __name__ == "__main__":
    main()