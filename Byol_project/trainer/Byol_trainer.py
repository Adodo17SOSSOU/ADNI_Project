import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm
import json
import os
import torch.distributed as dist

class BYOLTrainer:
    def __init__(self, model, optimizer, scheduler, device,
                 batch_size, epochs=100, ema_decay=0.996,
                 log_dir=None, checkpoint_dir=None):

        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.batch_size = batch_size
        self.epochs = epochs
        self.ema_decay = ema_decay

        self.log_dir = Path(log_dir) if log_dir else None
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.best_loss = float("inf")

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, epoch, loss):
        if self.checkpoint_dir and (not dist.is_initialized() or dist.get_rank() == 0):
            path = self.checkpoint_dir / f"byol_checkpoint_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'loss': loss,
            }, path)

    def save_best_encoder(self):
        if self.checkpoint_dir and (not dist.is_initialized() or dist.get_rank() == 0):
            torch.save(self.model.encoder.state_dict(), self.checkpoint_dir / "byol_pretrained_encoder.pt")

    def save_log(self, epoch, loss):
        if self.log_dir and (not dist.is_initialized() or dist.get_rank() == 0):
            log_path = self.log_dir / f"log_epoch_{epoch}.json"
            log_data = {
                "epoch": epoch,
                "loss": float(loss),
                "lr": self.scheduler.get_last_lr()[0]
            }
            with open(log_path, "w") as f:
                json.dump(log_data, f)

    def train(self, train_loader, use_amp=False):
        scaler = GradScaler(enabled=use_amp)
        print(f" Starting BYOL training for {self.epochs} epochs...")

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0

            if dist.is_initialized():
                train_loader.sampler.set_epoch(epoch)

            for (view1, view2) in tqdm(train_loader, desc=f"[Epoch {epoch+1}]"):
                view1, view2 = view1.to(self.device), view2.to(self.device)

                with autocast(enabled=use_amp):
                    # Forward through BYOL model
                    p1, z2_target, p2, z1_target = self.model(view1, view2)

                    # BYOL symmetric loss
                    loss = self.model.loss_fn(p1, z2_target) + self.model.loss_fn(p2, z1_target)

                self.optimizer.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

                # EMA update of target network
                self.model.update_target_network(ema_decay=self.ema_decay)

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            self.save_log(epoch, avg_loss)
            self.save_checkpoint(epoch, avg_loss)

            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_best_encoder()

            if epoch >= 5:
                self.scheduler.step()

            print(f"[Epoch {epoch+1}] Avg Loss: {avg_loss:.4f} | LR: {self.scheduler.get_last_lr()[0]:.6f}")

        print(" BYOL training completed.")
