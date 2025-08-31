# simclr.py
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
import json
from tqdm import tqdm
import torch.distributed as dist


class SimCLR:
    def __init__(self, model, optimizer, scheduler, device,
                 batch_size, temperature=0.5, epochs=100,
                 log_dir=None, checkpoint_dir=None):

        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = torch.nn.CrossEntropyLoss().to(device)
        self.batch_size = batch_size
        self.temperature = temperature
        self.epochs = epochs

        self.log_dir = Path(log_dir) if log_dir else None
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.best_loss = float('inf')

    def info_nce_loss(self, features):
        batch_size = features.shape[0] // 2
        labels = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(self.device)

        features = F.normalize(features, dim=1)
        similarity_matrix = torch.matmul(features, features.T)

        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.device)
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
        negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.device)

        logits = logits / self.temperature
        return logits, labels

    def save_checkpoint(self, epoch, loss):
        if self.checkpoint_dir and (not dist.is_initialized() or dist.get_rank() == 0):
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'loss': loss,
            }, checkpoint_path)

    def save_best_encoder(self):
        if self.checkpoint_dir and (not dist.is_initialized() or dist.get_rank() == 0):
            best_path = self.checkpoint_dir / "pretrained_encoder.pt"
            torch.save(self.model.state_dict(), best_path)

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
        start_epoch = 0

        # Resume training if a checkpoint exists
        if self.checkpoint_dir:
            #checkpoint_files = sorted(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
            checkpoint_files = sorted(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"), key=lambda x: int(x.stem.split('_')[-1]))
            if checkpoint_files:
                latest_ckpt = checkpoint_files[-1]
                checkpoint = torch.load(latest_ckpt, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                print(f" Resuming from {latest_ckpt.name}, epoch {start_epoch}")

        print(f" Start SimCLR training for {self.epochs} epochs (from epoch {start_epoch})...")

        for epoch in range(start_epoch, self.epochs):
            self.model.train()
            total_loss = 0

            if dist.is_initialized():
                train_loader.sampler.set_epoch(epoch)

            for images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs}"):
                images = torch.cat(images, dim=0).to(self.device)

                with autocast(enabled=use_amp):
                    features = self.model(images)
                    logits, labels = self.info_nce_loss(features)
                    loss = self.criterion(logits, labels)

                self.optimizer.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)

            self.save_log(epoch, avg_loss)
            self.save_checkpoint(epoch, avg_loss)

            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_best_encoder()

            if epoch >= 5:
                self.scheduler.step()

            print(f"[Epoch {epoch+1}]  Avg Loss: {avg_loss:.4f}, LR: {self.scheduler.get_last_lr()[0]:.6f}")

        print(" Training completed.")
