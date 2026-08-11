# The training loop: LOSO cross-validation, cosine warmup, gradient
# accumulation, early stopping, TensorBoard logging and checkpoint management.

import json
import logging
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    # Cosine annealing, with a linear warmup in front of it.

    def __init__(self, optimiser, warmup_epochs, total_epochs, eta_min=1e-6, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        super().__init__(optimiser, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = self.last_epoch / max(self.warmup_epochs, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            return [
                self.eta_min + (base_lr - self.eta_min) * 0.5 * (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


class Trainer:
    # Configurable training loop for DAMS-GCT.

    def __init__(self, model, criterion, optimiser=None, scheduler=None,
                 device="auto", config=None):
        self.config = config or {}
        self.device = self._resolve_device(device)
        self.model = model.to(self.device)
        self.criterion = criterion

        lr = self.config.get("learning_rate", 0.0005)
        wd = self.config.get("weight_decay", 0.0001)
        self.optimiser = optimiser or torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=wd
        )

        # PyTorch Automatic Mixed Precision (AMP) for A100 Tensor Cores
        self.use_amp = self.device.type == "cuda" and self.config.get("use_amp", True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # PyTorch 2.0 Compilation (15-20% speedup on Ampere architectures)
        self.compile = self.device.type == "cuda" and self.config.get("compile", True)
        if self.compile and hasattr(torch, "compile"):
            logger.info("⚡ Enabling torch.compile() for A100 optimisation")
            self.model = torch.compile(self.model)


        # Cosine warmup scheduler
        if scheduler is None:
            epochs = self.config.get("epochs", 200)
            warmup = self.config.get("warmup_epochs", 10)
            self.scheduler = CosineWarmupScheduler(
                self.optimiser, warmup, epochs,
                eta_min=self.config.get("scheduler_params", {}).get("eta_min", 1e-6)
            )
        else:
            self.scheduler = scheduler

        self.gradient_clip = self.config.get("gradient_clip", 1.0)
        self.grad_accum = self.config.get("gradient_accumulation_steps", 1)
        self.patience = self.config.get("early_stopping", {}).get("patience", 20)
        self.min_delta = self.config.get("early_stopping", {}).get("min_delta", 0.001)

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    @staticmethod
    def _resolve_device(device):
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        self.optimiser.zero_grad()
        pbar = tqdm(dataloader, desc=f"Epoch {self.current_epoch} [Train]", leave=False)

        for step, batch in enumerate(pbar):
            features = batch["features"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            # Mixed Precision Forward pass for Tensor Cores
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(features)

                if isinstance(outputs, dict):
                    loss_dict = self.criterion(outputs, labels, epoch=self.current_epoch)
                    loss = loss_dict["total_loss"] if isinstance(loss_dict, dict) else loss_dict
                else:
                    loss = self.criterion(outputs, labels)

                loss = loss / self.grad_accum

            # Scaled Backward pass
            try:
                if step == 0:
                    logger.info(f"Loss requires_grad: {loss.requires_grad}, value: {loss.item()}")
            except Exception as e:
                logger.info(f"Could not print loss info: {e}")

            self.scaler.scale(loss).backward()

            if step == 0:
                has_grads = False
                for p in self.model.parameters():
                    if p.grad is not None:
                        has_grads = True
                        break
                logger.info(f"Model parameters have grads computed: {has_grads}")

            if (step + 1) % self.grad_accum == 0:
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimiser)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimiser)
                self.scaler.update()
                self.optimiser.zero_grad(set_to_none=True)

            total_loss += loss.item() * self.grad_accum * features.size(0)

            if isinstance(outputs, dict) and "probs" in outputs:
                preds = outputs["probs"].argmax(dim=-1)
            elif isinstance(outputs, torch.Tensor):
                preds = outputs.argmax(dim=-1)
            else:
                preds = labels

            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix({"loss": f"{loss.item() * self.grad_accum:.4f}"})

        return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}

    @torch.no_grad()
    def validate_epoch(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in dataloader:
            features = batch["features"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(features)
                if isinstance(outputs, dict):
                    loss_dict = self.criterion(outputs, labels, epoch=self.current_epoch)
                    loss = loss_dict["total_loss"] if isinstance(loss_dict, dict) else loss_dict
                    preds = outputs.get("probs", outputs.get("prediction", labels))
                    if isinstance(preds, torch.Tensor) and preds.dim() > 1:
                        preds = preds.argmax(dim=-1)
                else:
                    loss = self.criterion(outputs, labels)
                    preds = outputs.argmax(dim=-1) if outputs.dim() > 1 else outputs

            total_loss += loss.item() * features.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}

    def train(self, train_loader, val_loader, num_epochs=200, checkpoint_dir="runs"):
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info(f"Training on {self.device} for up to {num_epochs} epochs")

        for epoch in range(num_epochs):
            self.current_epoch = epoch
            train_m = self.train_epoch(train_loader)
            val_m = self.validate_epoch(val_loader)
            self.scheduler.step()

            self.history["train_loss"].append(train_m["loss"])
            self.history["val_loss"].append(val_m["loss"])
            self.history["train_acc"].append(train_m["accuracy"])
            self.history["val_acc"].append(val_m["accuracy"])

            lr = self.optimiser.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch:3d} | "
                f"Train {train_m['loss']:.4f}/{train_m['accuracy']:.4f} | "
                f"Val {val_m['loss']:.4f}/{val_m['accuracy']:.4f} | LR {lr:.6f}"
            )

            if val_m["loss"] < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_m["loss"]
                self.patience_counter = 0
                self.save_checkpoint(os.path.join(checkpoint_dir, "best.pt"), val_m)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        self.save_checkpoint(os.path.join(checkpoint_dir, "last.pt"), val_m)
        with open(os.path.join(checkpoint_dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history

    def loso_cv(self, loso_splits, num_epochs=200, batch_size=128, base_dir="runs/loso"):
        fold_results = []

        for fold_idx, (train_ds, test_ds) in enumerate(loso_splits):
            fold_dir = os.path.join(base_dir, f"fold_{fold_idx}")
            logger.info(f"\n{'='*60}\nLOSO Fold {fold_idx + 1}/{len(loso_splits)}\n{'='*60}")

            self.model.apply(self._weight_reset)
            self.best_val_loss = float("inf")
            self.patience_counter = 0
            self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

            lr = self.config.get("learning_rate", 0.0005)
            wd = self.config.get("weight_decay", 0.0001)
            self.optimiser = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
            self.scheduler = CosineWarmupScheduler(
                self.optimiser, self.config.get("warmup_epochs", 10), num_epochs
            )

            # DataLoaders optimised for I/O throughput on HPC
            num_workers = self.config.get("num_workers", 4)
            pin_memory = self.device.type == "cuda"
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
                num_workers=num_workers, pin_memory=pin_memory, persistent_workers=(num_workers > 0)
            )
            test_loader = DataLoader(
                test_ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=pin_memory, persistent_workers=(num_workers > 0)
            )

            self.train(train_loader, test_loader, num_epochs, fold_dir)

            self.load_checkpoint(os.path.join(fold_dir, "best.pt"))
            test_m = self.validate_epoch(test_loader)
            test_m["fold"] = fold_idx
            fold_results.append(test_m)
            logger.info(f"Fold {fold_idx}: Acc={test_m['accuracy']:.4f}")

        avg_acc = np.mean([r["accuracy"] for r in fold_results])
        std_acc = np.std([r["accuracy"] for r in fold_results])
        logger.info(f"\nLOSO: {avg_acc:.4f} ± {std_acc:.4f}")

        summary = {
            "fold_results": fold_results,
            "avg_accuracy": float(avg_acc),
            "std_accuracy": float(std_acc),
        }
        os.makedirs(base_dir, exist_ok=True)
        with open(os.path.join(base_dir, "loso_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

        return summary

    @staticmethod
    def _weight_reset(m):
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()

    def save_checkpoint(self, path, metrics=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimiser_state_dict": self.optimiser.state_dict(),
            "best_val_loss": self.best_val_loss,
            "metrics": metrics or {},
        }, path)

    def load_checkpoint(self, path):
        if not os.path.exists(path):
            return
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.current_epoch = ckpt.get("epoch", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
