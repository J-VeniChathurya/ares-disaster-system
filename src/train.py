"""
src/train.py
------------
Train the ARES model on tier1 + tier3 data.

Run from the ARES/ project root:
    python src/train.py

On Kaggle, paste this file's contents into a code cell and run it.
Everything is controlled from config.py — no command-line args needed.
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from pathlib import Path
from torchmetrics import JaccardIndex, F1Score

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from src.dataset import XBDDataset, find_scene_pairs, split_pairs
from src.model import ARESModel


# ── Loss functions ────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        if logits.shape[1] > 1:
            # Multi-class: softmax + one-hot
            probs = torch.softmax(logits, dim=1)
            tgt   = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        else:
            probs = torch.sigmoid(logits)
            tgt   = targets.unsqueeze(1).float()
        inter = (probs * tgt).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + tgt.sum(dim=(2, 3))
        dice  = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class OrdinalLoss(nn.Module):
    """
    Penalises predictions further from ground truth more heavily.
    Predicting class 3 (destroyed) as 0 (no-damage) costs more than predicting it as 2 (major).
    This is the "pro" feature that makes damage grading much more accurate.
    """
    def __init__(self, num_classes=4):
        super().__init__()
        # weight[true_class, pred_class] = |true - pred|
        w = torch.zeros(num_classes, num_classes)
        for i in range(num_classes):
            for j in range(num_classes):
                w[i, j] = abs(i - j)
        self.register_buffer("w", w)

    def forward(self, logits, targets):
        ce       = F.cross_entropy(logits, targets, reduction="none")
        pred_cls = logits.argmax(dim=1)
        penalty  = self.w[targets, pred_cls]
        return (ce * (1 + 0.3 * penalty)).mean()


# ── Lightning training module ─────────────────────────────────────────────────

class ARESLightning(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model        = ARESModel()
        self.ordinal_loss = OrdinalLoss(num_classes=4)
        self.dice_loss    = DiceLoss()
        self.bce_loss     = nn.BCEWithLogitsLoss()

        self.train_iou = JaccardIndex(task="multiclass", num_classes=4, average="macro")
        self.val_iou   = JaccardIndex(task="multiclass", num_classes=4, average="macro")
        self.val_f1    = F1Score(task="multiclass",     num_classes=4, average="macro")

    # ── Core forward ───────────────────────────────────────────────────────
    def forward(self, pre, post):
        return self.model(pre, post)

    # ── Shared loss computation ─────────────────────────────────────────────
    def _compute_loss(self, batch):
        out = self(batch["pre"], batch["post"])

        # Damage: ordinal CE + Dice
        l_dmg = (
            self.ordinal_loss(out["damage"], batch["damage"])
            + self.dice_loss(out["damage"], batch["damage"])
        ) / 2 * cfg.LAMBDA_DAMAGE

        # Flood: BCE + Dice
        l_fld = (
            self.bce_loss(out["flood"].squeeze(1), batch["flood"].float())
            + self.dice_loss(out["flood"], batch["flood"].unsqueeze(1))
        ) / 2 * cfg.LAMBDA_FLOOD

        # Change: BCE
        l_chg = self.bce_loss(
            out["change"].squeeze(1), batch["change"].float()
        ) * cfg.LAMBDA_CHANGE

        total = l_dmg + l_fld + l_chg
        return total, out

    # ── Training step ───────────────────────────────────────────────────────
    def training_step(self, batch, _):
        loss, out = self._compute_loss(batch)
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        pred = out["damage"].argmax(1)
        self.train_iou.update(pred, batch["damage"])
        return loss

    def on_train_epoch_end(self):
        self.log("train/mIoU", self.train_iou.compute(), prog_bar=True)
        self.train_iou.reset()

    # ── Validation step ─────────────────────────────────────────────────────
    def validation_step(self, batch, _):
        loss, out = self._compute_loss(batch)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        pred = out["damage"].argmax(1)
        self.val_iou.update(pred, batch["damage"])
        self.val_f1.update(pred,  batch["damage"])
        return loss

    def on_validation_epoch_end(self):
        self.log("val/mIoU", self.val_iou.compute(), prog_bar=True)
        self.log("val/F1",   self.val_f1.compute(),  prog_bar=True)
        self.val_iou.reset()
        self.val_f1.reset()

    # ── Optimizer + LR schedule ─────────────────────────────────────────────
    def configure_optimizers(self):
        import numpy as np
        opt = torch.optim.AdamW(
            self.parameters(),
            lr           = cfg.LR,
            weight_decay = cfg.WEIGHT_DECAY,
        )
        # Cosine annealing with 5-epoch warmup
        warmup = 5
        def lr_fn(epoch):
            if epoch < warmup:
                return epoch / warmup
            progress = (epoch - warmup) / max(cfg.MAX_EPOCHS - warmup, 1)
            return 0.5 * (1 + np.cos(np.pi * progress))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


# ── Main training function ────────────────────────────────────────────────────

def train():
    print("=" * 55)
    print("  ARES — Training")
    print("=" * 55)
    print(f"  Dataset : {cfg.TIER1_DIR}  +  {cfg.TIER3_DIR}")
    print(f"  Chip    : {cfg.CHIP_SIZE}px")
    print(f"  Batch   : {cfg.BATCH_SIZE}")
    print(f"  Epochs  : {cfg.MAX_EPOCHS}")
    print(f"  Device  : {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 55)

    # ── Load all scene pairs from tier1 + tier3 ────────────────────────────
    all_pairs = find_scene_pairs([cfg.TIER1_DIR, cfg.TIER3_DIR])
    if not all_pairs:
        print("\nERROR: No scene pairs found.")
        print(f"  Check that these paths exist:")
        print(f"    {cfg.TIER1_DIR}/images/")
        print(f"    {cfg.TIER3_DIR}/images/")
        return

    train_p, val_p, test_p = split_pairs(all_pairs, cfg.TRAIN_RATIO, cfg.VAL_RATIO)
    print(f"\nSplit — Train: {len(train_p)}  Val: {len(val_p)}  Test: {len(test_p)}")

    # ── DataLoaders ────────────────────────────────────────────────────────
    train_ds = XBDDataset(train_p, is_train=True)
    val_ds   = XBDDataset(val_p,   is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )

    # ── Callbacks ──────────────────────────────────────────────────────────
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor

    Path(cfg.CHECKPOINT_DIR).mkdir(exist_ok=True)

    ckpt_cb = ModelCheckpoint(
        dirpath   = cfg.CHECKPOINT_DIR,
        filename  = "best",
        monitor   = "val/mIoU",
        mode      = "max",
        save_top_k = 1,
        save_last  = True,
        verbose    = True,
    )
    early_cb = EarlyStopping(monitor="val/mIoU", patience=10, mode="max", verbose=True)
    lr_cb    = LearningRateMonitor(logging_interval="epoch")

    # ── Trainer ────────────────────────────────────────────────────────────
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = pl.Trainer(
        max_epochs             = cfg.MAX_EPOCHS,
        accelerator            = accelerator,
        devices                = 1,
        precision              = "16-mixed" if accelerator == "gpu" else 32,
        callbacks              = [ckpt_cb, early_cb, lr_cb],
        gradient_clip_val      = 1.0,
        accumulate_grad_batches = 2,   # effective batch = BATCH_SIZE * 2
        log_every_n_steps      = 5,
    )

    # ── Train ──────────────────────────────────────────────────────────────
    module = ARESLightning()
    print(f"\nStarting training ...\n")
    trainer.fit(module, train_loader, val_loader)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Best checkpoint : {ckpt_cb.best_model_path}")
    print(f"  Best val/mIoU   : {ckpt_cb.best_model_score:.4f}")
    print(f"{'='*55}")

    # ── Quick evaluation on test set ───────────────────────────────────────
    if test_p:
        test_ds     = XBDDataset(test_p, is_train=False)
        test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS)
        print("\nRunning test evaluation ...")
        results = trainer.validate(module, test_loader, ckpt_path="best")
        print("Test results:")
        for r in results:
            for k, v in r.items():
                print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    train()