import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import os
import csv
from pathlib import Path
from tqdm import tqdm
import time
import numpy as np
import tifffile

from config import config
from dataset import get_dataloaders
from model import LightFieldNetwork
from utils import create_directories, save_checkpoint
from importance_sampler import (
    create_importance_sampler,
    update_importance_weights,
    get_importance_statistics
)


class LightFieldTrainer:
    def __init__(self, model, device, rank, world_size):
        # Set the primary device and process metadata.
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.base_model = model  # Keep a reference to the original model.
        
        # Set up multi-GPU training.
        if config.use_multi_gpu:
            print(f"\nProcess {rank}: Wrapping model with DistributedDataParallel")
            # Move the model to the GPU assigned to this process.
            self.base_model = self.base_model.to(device)
            # Wrap the model with DDP.
            self.model = DDP(self.base_model, device_ids=[rank], output_device=rank)
            if rank == 0:
                print(f"   Total GPUs: {world_size}")
        else:
            self.model = model.to(device)
            if rank == 0:
                print(f"\nUsing single device: {device}")
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.99)
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs,
            eta_min=config.lr_min
        )
        
        # Mixed-precision training
        self.use_amp = config.use_amp and 'cuda' in str(device)
        self.scaler = GradScaler() if self.use_amp else None
        
        
        # Create the TensorBoard writer in the main process only.
        if rank == 0:
            self.writer = SummaryWriter(config.tensorboard_dir)
        else:
            self.writer = None
        
        # Performance statistics
        self.epoch_times = []
        self.timing_csv_path = None
        if self.rank == 0 and config.enable_epoch_timing:
            self.timing_csv_path = Path(config.exp_dir) / 'epoch_training_times.csv'
            with open(self.timing_csv_path, 'w', newline='', encoding='utf-8') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([
                    'epoch',
                    'train_time_seconds',
                    'train_time_minutes',
                    'sampling_mode'
                ])
            print(f"Epoch timing CSV initialized: {self.timing_csv_path}")
        
        # Current training and validation data loaders
        self.train_loader = None
        self.val_loader = None
        
        # Importance sampler
        self.importance_sampler = None
        self.loss_history = []
        
    def set_dataloaders(self, train_loader, val_loader):
        """Set the new data loaders."""
        self.train_loader = train_loader
        self.val_loader = val_loader

    def _start_epoch_timer(self):
        """Start the epoch timer, synchronizing CUDA first so asynchronous work is timed accurately."""
        if not config.enable_epoch_timing:
            return None

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _finish_epoch_timer(self, epoch, start_time):
        """Stop the epoch timer and append the result to the CSV from the main process."""
        if start_time is None:
            return None

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        epoch_time = time.perf_counter() - start_time

        # In DDP, use the slowest process's elapsed time as the epoch wall-clock time.
        if config.use_multi_gpu and dist.is_available() and dist.is_initialized():
            elapsed = torch.tensor(epoch_time, dtype=torch.float64, device=self.device)
            dist.reduce(elapsed, dst=0, op=dist.ReduceOp.MAX)
            if self.rank == 0:
                epoch_time = elapsed.item()

        if self.rank == 0:
            self.epoch_times.append(epoch_time)
            with open(self.timing_csv_path, 'a', newline='', encoding='utf-8') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([
                    epoch + 1,
                    f'{epoch_time:.6f}',
                    f'{epoch_time / 60:.6f}',
                    config.sampling_mode
                ])
            print(f"Epoch {epoch + 1} training time: {epoch_time:.2f}s")

        return epoch_time
        
    def normalize_coordinates(self, x, y, t):
        """Normalize the x, y, and t coordinates to [0, 1]."""
        x_norm = x / (config.image_size[0] - 1)
        y_norm = y / (config.image_size[1] - 1)
        t_norm = t / (config.num_t_stacks * 9 - 1)
        
        coords = torch.stack([x_norm, y_norm, t_norm], dim=-1)
        return coords.to(self.device)
    
    def render_validation_image(self, epoch, val_loss):
        """Render validation images to monitor training progress in the main process only."""
        if self.rank != 0:
            return
            
        self.model.eval()
        
        # Select the middle time point.
        t = (config.num_t_stacks * 9 - 1) // 2
        
        # Select the central angular view to render.
        target_u = (config.num_views - 1) // 2
        target_v = (config.num_views - 1) // 2
     
        width, height = config.image_size
        
        # Generate all spatial coordinates.
        x_coords = torch.arange(0, width, device=self.device).float()
        y_coords = torch.arange(0, height, device=self.device).float()
        X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')
        
        x_flat = X.flatten()
        y_flat = Y.flatten()
        t_flat = torch.full_like(x_flat, t)
        
        # Process coordinates in batches.
        batch_size = config.render_batch_size
        result = []
        
        with torch.no_grad():
            for i in range(0, len(x_flat), batch_size):
                batch_x = x_flat[i:i+batch_size]
                batch_y = y_flat[i:i+batch_size]
                batch_t = t_flat[i:i+batch_size]
                
                coords = self.normalize_coordinates(batch_x, batch_y, batch_t)
          
                if self.use_amp:
                    with autocast():
                        # Get the outputs for all views.
                        angular_output = self.model(coords)  # [batch, num_views, num_views]
                        # Extract the target view.
                        batch_result = angular_output[:, target_u, target_v]
                else:
                    angular_output = self.model(coords)
                    batch_result = angular_output[:, target_u, target_v]
                
                result.append(batch_result.cpu())
        
        # Reshape the output into an image and convert it back to 16-bit.
        full_frame = torch.cat(result).reshape(width, height)
        full_frame_np = full_frame.numpy().transpose()
        full_frame_16bit = np.clip(full_frame_np * 65535, 0, 65535).astype(np.uint16)
        
        # Save the image.
        output_path = Path(config.output_dir) / f"epoch_{epoch:03d}_loss_{val_loss:.6f}_u{target_u}_v{target_v}.tif"
        tifffile.imwrite(output_path, full_frame_16bit)
        print(f"  Rendered validation image: {output_path.name}")
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        batch_times = []
        
        # Track losses for importance sampling.
        batch_indices = []
        batch_losses = []
        
        epoch_start = self._start_epoch_timer()
        
        # With importance sampling, compute the sampler's index order in advance and store it in the dataset.
        # Both iterations produce the same indices because the sampler uses a fixed seed plus the epoch.
        if self.importance_sampler is not None:
            sampler_indices = list(iter(self.importance_sampler))
            self.train_loader.dataset.set_current_indices(torch.tensor(sampler_indices, dtype=torch.long))
        
        # Show the progress bar in the main process only.
        if self.rank == 0:
            pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        else:
            pbar = self.train_loader
        
        for batch_idx, (x, y, t, angular_targets) in enumerate(pbar):
            batch_start = time.time()
            
            # Record the original batch indices when using importance sampling.
            if self.importance_sampler is not None and self.train_loader.dataset.current_indices is not None:
                current_batch_indices = self.train_loader.dataset.current_indices[
                    batch_idx * self.train_loader.batch_size:
                    (batch_idx + 1) * self.train_loader.batch_size
                ]
                batch_indices.append(current_batch_indices)
            
            # Normalize the x, y, and t coordinates.
            coords = self.normalize_coordinates(x, y, t)
            angular_targets = angular_targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Use mixed-precision training.
            if self.use_amp:
                with autocast():
                    angular_predictions = self.model(coords)
                    # Compute the loss through the model's compute_loss method.
                    if hasattr(self.model, 'module'):  # DDP model
                        loss = self.model.module.compute_loss(
                            angular_predictions, angular_targets
                        )
                    else:
                        loss = self.model.compute_loss(
                            angular_predictions, angular_targets
                        )
                
                self.scaler.scale(loss).backward()
                
                # Clip gradients.
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=config.grad_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                angular_predictions = self.model(coords)
                if hasattr(self.model, 'module'):
                    loss = self.model.module.compute_loss(
                        angular_predictions, angular_targets
                    )
                else:
                    loss = self.model.compute_loss(
                        angular_predictions, angular_targets
                    )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=config.grad_clip)
                self.optimizer.step()
            
            total_loss += loss.item()
            batch_time = time.time() - batch_start
            batch_times.append(batch_time)
            
            # Record the loss per (x, y, t) location for importance sampling.
            if self.importance_sampler is not None:
                with torch.no_grad():
                    # Average each (x, y, t) sample's loss across all views.
                    sample_losses = torch.nn.functional.mse_loss(
                        angular_predictions.reshape(angular_predictions.shape[0], -1),
                        angular_targets.reshape(angular_targets.shape[0], -1),
                        reduction='none'
                    ).mean(dim=1)  # Mean loss per (x, y, t) location
                    batch_losses.append(sample_losses.cpu())
            
            # Update the progress bar and log metrics in the main process only.
            if self.rank == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                gpu_info = f"DDP:{self.world_size}GPUs" if config.use_multi_gpu else "Single"
                pbar.set_postfix({
                    'Loss': f'{loss.item():.6f}',
                    'LR': f'{current_lr:.2e}',
                    'Time': f'{batch_time:.3f}s',
                    'Mode': gpu_info
                })
                
                # Log to TensorBoard.
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), global_step)
                self.writer.add_scalar('train/lr', current_lr, global_step)
                
                # Print throughput statistics every 100 batches.
                if (batch_idx + 1) % 100 == 0:
                    avg_batch_time = sum(batch_times[-100:]) / min(100, len(batch_times))
                    samples_per_sec = config.batch_size / avg_batch_time
                    print(f"\n  Average speed: {samples_per_sec:.0f} samples/sec")
                    print(f"  Note: Each sample contains {config.num_views}×{config.num_views} angular views")
                    if config.use_multi_gpu:
                        samples_per_gpu = samples_per_sec / self.world_size
                        print(f"  Per GPU: {samples_per_gpu:.0f} samples/sec")
        
        avg_loss = total_loss / len(self.train_loader)
        avg_batch_time = sum(batch_times) / len(batch_times) if batch_times else 0
        
        # Update the importance sampling weights per (x, y, t) location.
        if self.importance_sampler is not None and batch_indices and batch_losses:
            all_indices = torch.cat([torch.tensor(idx) for idx in batch_indices])
            all_losses = torch.cat(batch_losses)
            update_importance_weights(self.importance_sampler, all_indices, all_losses)
            
            # Print importance sampling statistics.
            if self.rank == 0:
                stats = get_importance_statistics(self.importance_sampler)
                if stats['sampling_mode'] == 'importance':
                    print(f"Importance Sampling Stats (per (x,y,t) position):")
                    print(f"  Mean loss: {stats['mean_loss']:.6f}")
                    print(f"  Max/Min weight: {stats['max_weight']:.6f}/{stats['min_weight']:.6f}")

        epoch_time = self._finish_epoch_timer(epoch, epoch_start)

        if self.rank == 0:
            print(f"Average batch time: {avg_batch_time:.3f}s")
            if avg_batch_time > 0:
                print(f"Throughput: {config.batch_size / avg_batch_time:.0f} samples/sec")
        
        return avg_loss
    
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        
        # Show the progress bar in the main process only.
        if self.rank == 0:
            val_pbar = tqdm(self.val_loader, desc='Validation')
        else:
            val_pbar = self.val_loader
        
        with torch.no_grad():
            for x, y, t, angular_targets in val_pbar:
                coords = self.normalize_coordinates(x, y, t)
                angular_targets = angular_targets.to(self.device)
                
                if self.use_amp:
                    with autocast():
                        angular_predictions = self.model(coords)
                        if hasattr(self.model, 'module'):
                            loss = self.model.module.compute_loss(
                                angular_predictions, angular_targets
                            )
                        else:
                            loss = self.model.compute_loss(
                                angular_predictions, angular_targets
                            )
                else:
                    angular_predictions = self.model(coords)
                    if hasattr(self.model, 'module'):
                        loss = self.model.module.compute_loss(
                            angular_predictions, angular_targets
                        )
                    else:
                        loss = self.model.compute_loss(
                            angular_predictions, angular_targets
                        )
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        if self.rank == 0:
            self.writer.add_scalar('val/loss', avg_loss, epoch)
            
            # Render validation images.
            print("\nRendering validation image...")
            self.render_validation_image(epoch, avg_loss)
        
        return avg_loss
    
    def save_checkpoint_ddp(self, epoch, val_loss, filepath):
        """Save a checkpoint from the main process, including when using DDP."""
        if self.rank != 0:
            return
            
        # Get the underlying model from the DDP wrapper.
        if config.use_multi_gpu:
            model_to_save = self.model.module
        else:
            model_to_save = self.model
        
        save_checkpoint(model_to_save, self.optimizer, epoch, val_loss, filepath)
    
    def train_with_temporal_sampling(self):
        """Train with staged sparse sampling along the time axis."""
        best_val_loss = float('inf')
        current_epoch = 0
        
        if self.rank == 0:
            print("\n" + "="*60)
            print("Starting staged training with temporal sparse sampling...")
            if config.use_multi_gpu:
                print(f"Using {self.world_size} GPUs with DistributedDataParallel")
            print("="*60)
        
        # Loop over the training stages.
        for stage_idx, (stage_epochs, temporal_rate) in enumerate(config.temporal_sampling_schedule):
            if self.rank == 0:
                print("\n" + "="*60)
                print(f"STAGE {stage_idx + 1}: {stage_epochs} epochs with {temporal_rate*100:.0f}% temporal sampling")
                print("="*60)
                print(f"\nPreparing datasets for stage {stage_idx + 1}...")
            
            # Create data loaders for the current stage.
            train_loader, val_loader, importance_sampler = get_dataloaders(
                config.data_path,
                config.batch_size,
                config.train_split,
                config.num_workers,
                temporal_sampling_rate=temporal_rate,
                random_sample=False,  # Use uniform temporal sampling in staged mode.
                rank=self.rank,
                world_size=self.world_size,
                use_ddp=config.use_multi_gpu,
                use_importance_sampling=config.use_importance_sampling,
                importance_ratio=config.importance_ratio
            )
            
            # Set the importance sampler.
            self.importance_sampler = importance_sampler
            
            if self.rank == 0:
                print(f"Training samples: {len(train_loader.dataset):,}")
                print(f"Validation samples: {len(val_loader.dataset):,}")
                print(f"Batches per epoch: {len(train_loader)}")
            
            # Update the trainer's data loaders.
            self.set_dataloaders(train_loader, val_loader)
            
            # Run the epochs for the current stage.
            for stage_epoch in range(stage_epochs):
                # Set the epoch on the distributed sampler.
                if hasattr(train_loader.sampler, 'set_epoch'):
                    train_loader.sampler.set_epoch(current_epoch)
                
                # Train for one epoch.
                train_loss = self.train_epoch(current_epoch)
                
                # Run validation.
                val_loss = self.validate(current_epoch)
                
                # Update the learning rate.
                self.scheduler.step()
                
                if self.rank == 0:
                    print(f'\n{"="*60}')
                    print(f'Epoch {current_epoch} (Stage {stage_idx + 1}, {temporal_rate*100:.0f}% sampling):')
                    print(f'Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}')
                    if config.use_multi_gpu:
                        print(f'Mode: DistributedDataParallel with {self.world_size} GPUs')
                    print(f'{"="*60}\n')
                
                # Save the checkpoint in the main process only.
                if self.rank == 0:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.save_checkpoint_ddp(current_epoch, val_loss, 
                                                Path(config.checkpoint_dir) / 'best_model.pth')
                        print(f"New best model saved! (val_loss: {val_loss:.6f})")
                    
                    if current_epoch % config.save_interval == 0:
                        self.save_checkpoint_ddp(current_epoch, val_loss,
                                                Path(config.checkpoint_dir) / f'checkpoint_epoch_{current_epoch}.pth')
                
                current_epoch += 1
        
        self._finish_training(best_val_loss)
    
    def train_with_random_sampling(self):
        """Train with random sampling."""
        best_val_loss = float('inf')
        
        if self.rank == 0:
            print("\n" + "="*60)
            print("Starting random sampling training...")
            print(f"Fixed sampling rate: {config.random_sampling_rate*100:.1f}% per epoch")
            if config.use_multi_gpu:
                print(f"Using {self.world_size} GPUs with DistributedDataParallel")
            print("="*60)
        
        # Create a fixed validation set first.
        if self.rank == 0:
            print("\nCreating fixed validation dataset...")
        
        _, val_loader, _ = get_dataloaders(
            config.data_path,
            config.batch_size,
            config.train_split,
            config.num_workers,
            temporal_sampling_rate=config.random_sampling_rate,
            random_sample=True,
            val_random_seed=42,  # Fixed random seed for the validation set
            rank=self.rank,
            world_size=self.world_size,
            use_ddp=config.use_multi_gpu
        )
        
        if self.rank == 0:
            print(f"Validation samples (fixed): {len(val_loader.dataset):,}")
        
        # Run all training epochs.
        for epoch in range(config.num_epochs):
            if self.rank == 0:
                print("\n" + "="*60)
                print(f"EPOCH {epoch + 1}/{config.num_epochs}")
                print("="*60)
                print(f"\nCreating new randomly sampled training dataset for epoch {epoch + 1}...")
            
            # Rebuild the training dataset each epoch with a new random sample.
            train_loader, _, importance_sampler = get_dataloaders(
                config.data_path,
                config.batch_size,
                config.train_split,
                config.num_workers,
                temporal_sampling_rate=config.random_sampling_rate,
                random_sample=True,
                val_random_seed=42,
                rank=self.rank,
                world_size=self.world_size,
                use_ddp=config.use_multi_gpu,
                use_importance_sampling=config.use_importance_sampling,
                importance_ratio=config.importance_ratio
            )
            
            # Set the importance sampler.
            self.importance_sampler = importance_sampler
            
            if self.rank == 0:
                print(f"Training samples (resampled): {len(train_loader.dataset):,}")
                print(f"Batches per epoch: {len(train_loader)}")
            
            # Update the trainer's data loaders.
            self.set_dataloaders(train_loader, val_loader)
            
            # Set the epoch on the distributed sampler.
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            # Train for one epoch.
            train_loss = self.train_epoch(epoch)
            
            # Run validation.
            val_loss = self.validate(epoch)
            
            # Update the learning rate.
            self.scheduler.step()
            
            if self.rank == 0:
                print(f'\n{"="*60}')
                print(f'Epoch {epoch} ({config.random_sampling_rate*100:.1f}% random sampling):')
                print(f'Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}')
                print(f'{"="*60}\n')
            
            # Save the checkpoint in the main process only.
            if self.rank == 0:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint_ddp(epoch, val_loss, 
                                            Path(config.checkpoint_dir) / 'best_model.pth')
                    print(f"New best model saved! (val_loss: {val_loss:.6f})")
                
                if epoch % config.save_interval == 0:
                    self.save_checkpoint_ddp(epoch, val_loss,
                                            Path(config.checkpoint_dir) / f'checkpoint_epoch_{epoch}.pth')
        
        self._finish_training(best_val_loss)
    
    def train_with_whole_data(self):
        """Train on the full dataset."""
        best_val_loss = float('inf')
        
        if self.rank == 0:
            print("\n" + "="*60)
            print("Starting WHOLE DATA training mode...")
            print(f"Training on 100% of all data")
            print(f"Validation on last {(1-config.train_split)*100:.1f}% of data (subset of training)")
            if config.use_multi_gpu:
                print(f"Using {self.world_size} GPUs with DistributedDataParallel")
            print("="*60)
        
        # Create the datasets in whole-data mode.
        if self.rank == 0:
            print("\nCreating datasets for whole data mode...")
        
        train_loader, val_loader, importance_sampler = get_dataloaders(
            config.data_path,
            config.batch_size,
            config.train_split,
            config.num_workers,
            temporal_sampling_rate=1.0,  # Use all time points.
            random_sample=False,
            val_random_seed=42,
            rank=self.rank,
            world_size=self.world_size,
            use_ddp=config.use_multi_gpu,
            whole_data_mode=True,  # Enable whole-data mode.
            use_importance_sampling=config.use_importance_sampling,
            importance_ratio=config.importance_ratio
        )
        
        # Set the importance sampler.
        self.importance_sampler = importance_sampler
        
        if self.rank == 0:
            print(f"Training samples (all data): {len(train_loader.dataset):,}")
            print(f"Validation samples (subset): {len(val_loader.dataset):,}")
            print(f"Batches per epoch: {len(train_loader)}")
            print("Note: Validation set is a subset of training set in whole data mode")
        
        # Set the data loaders.
        self.set_dataloaders(train_loader, val_loader)
        
        # Run all training epochs.
        for epoch in range(config.num_epochs):
            if self.rank == 0:
                print("\n" + "="*60)
                print(f"EPOCH {epoch + 1}/{config.num_epochs}")
                print("="*60)
            
            # Set the epoch on the distributed sampler.
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            # Train for one epoch.
            train_loss = self.train_epoch(epoch)
            
            # Run validation.
            val_loss = self.validate(epoch)
            
            # Update the learning rate.
            self.scheduler.step()
            
            if self.rank == 0:
                print(f'\n{"="*60}')
                print(f'Epoch {epoch} (Whole data mode):')
                print(f'Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}')
                print(f'{"="*60}\n')
            
            # Save the checkpoint in the main process only.
            if self.rank == 0:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint_ddp(epoch, val_loss, 
                                            Path(config.checkpoint_dir) / 'best_model.pth')
                    print(f"New best model saved! (val_loss: {val_loss:.6f})")
                
                if epoch % config.save_interval == 0:
                    self.save_checkpoint_ddp(epoch, val_loss,
                                            Path(config.checkpoint_dir) / f'checkpoint_epoch_{epoch}.pth')
        
        self._finish_training(best_val_loss)
    
    def _finish_training(self, best_val_loss):
        """Print the training summary."""
        if self.rank == 0:
            print("\n" + "="*60)
            print("Training completed!")
            if config.enable_epoch_timing and self.epoch_times:
                avg_epoch_time = sum(self.epoch_times) / len(self.epoch_times)
                print(f"Average training epoch time: {avg_epoch_time:.2f}s")
                print(f"Total timed training time: {sum(self.epoch_times)/60:.2f} minutes")
                print(f"Timing CSV: {self.timing_csv_path}")
            print(f"Best validation loss: {best_val_loss:.6f}")
            if config.use_multi_gpu:
                print(f"GPUs used: {self.world_size} (DistributedDataParallel)")
            print("="*60)
            
            if self.writer:
                self.writer.close()


def _create_model():
    """Create the model from the configuration parameters."""
    return LightFieldNetwork(
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        spatial_encoding_L=config.spatial_encoding_L,
        temporal_encoding_L=config.temporal_encoding_L,
        num_views=config.num_views,
        view_list=config.view_list,
        image_size=config.image_size,
        l2_coeff=config.l2_coeff,
        omit_background=config.omit_background,
        omit_coeff=config.omit_coeff,
        omit_threshold=config.omit_threshold,
    )


def setup_ddp(rank, world_size):
    """Initialize the distributed process group."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # Initialize the process group.
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    
    # Select the GPU for this process.
    torch.cuda.set_device(rank)


def cleanup_ddp():
    """Tear down the distributed process group."""
    dist.destroy_process_group()


def train_ddp(rank, world_size):
    """Run training in one process."""
    # Initialize the distributed environment.
    setup_ddp(rank, world_size)
    
    # Create directories in the main process only.
    if rank == 0:
        create_directories()
        print(f"Starting experiment: {config.exp_name}")
        print(f"Experiment directory: {config.exp_dir}")
        
        # Print GPU memory usage.
        for logical_gpu_id in range(world_size):
            physical_gpu_id = config.gpu_ids[logical_gpu_id]
            torch.cuda.set_device(logical_gpu_id)
            total_memory = torch.cuda.get_device_properties(logical_gpu_id).total_memory / (1024**3)
            allocated_memory = torch.cuda.memory_allocated(logical_gpu_id) / (1024**3)
            print(f"Logical GPU {logical_gpu_id} (Physical GPU {physical_gpu_id}): {torch.cuda.get_device_name(logical_gpu_id)}")
            print(f"  Total memory: {total_memory:.2f} GB")
            print(f"  Allocated: {allocated_memory:.2f} GB")
    
    # Set the device for this process.
    device = torch.device(f'cuda:{rank}')
    
    # Initialize the model.
    model = _create_model()
    
    # Print the model parameter count in the main process only.
    if rank == 0:
        from utils import count_parameters
        print(f"\nModel parameters: {count_parameters(model):,}")
        print(f"Output dimensions: {config.num_views}×{config.num_views} angular views per (x,y,t)")
    
    # Initialize the trainer.
    trainer = LightFieldTrainer(model, device, rank, world_size)
    
    # Select the training method for the configured sampling mode.
    if config.sampling_mode == 'staged':
        trainer.train_with_temporal_sampling()
    elif config.sampling_mode == 'random':
        trainer.train_with_random_sampling()
    elif config.sampling_mode == 'whole':
        trainer.train_with_whole_data()
    else:
        raise ValueError(f"Invalid sampling_mode: {config.sampling_mode}")
    
    # Clean up the distributed environment.
    cleanup_ddp()


def main():
    """Start training."""
    if config.use_multi_gpu and len(config.gpu_ids) > 1:
        # Use DDP for multi-GPU training.
        world_size = len(config.gpu_ids)
        
        # Launch the training processes with spawn.
        import torch.multiprocessing as mp
        mp.spawn(train_ddp, args=(world_size,), nprocs=world_size, join=True)
    else:
        # Train on one GPU or the CPU.
        if len(config.gpu_ids) == 1:
            device = torch.device(f'cuda:{config.gpu_ids[0]}')
        else:
            device = torch.device('cpu')
        
        # Create the output directories.
        create_directories()
        
        print(f"Starting experiment: {config.exp_name}")
        print(f"Experiment directory: {config.exp_dir}")
        print(f"Device: {device}")
        
        # Initialize the model.
        model = _create_model()
        
        # Print the model parameter count.
        from utils import count_parameters
        print(f"\nModel parameters: {count_parameters(model):,}")
        print(f"Output dimensions: {config.num_views}×{config.num_views} angular views per (x,y,t)")
        
        # Initialize the trainer.
        trainer = LightFieldTrainer(model, device, rank=0, world_size=1)
        
        # Select the training method for the configured sampling mode.
        if config.sampling_mode == 'staged':
            trainer.train_with_temporal_sampling()
        elif config.sampling_mode == 'random':
            trainer.train_with_random_sampling()
        elif config.sampling_mode == 'whole':
            trainer.train_with_whole_data()
        else:
            raise ValueError(f"Invalid sampling_mode: {config.sampling_mode}")

if __name__ == "__main__":
    main()