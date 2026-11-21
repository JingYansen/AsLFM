"""
Importance Sampling for Angular-wise Light Field Training

This importance sampler treats each (x, y, t) location as a sample with
num_views by num_views angular outputs. It adjusts sampling probabilities based
on past losses so that the model sees difficult spatiotemporal locations more often.
"""

import torch
import numpy as np
from torch.utils.data import Sampler
from typing import Optional, List
import random


class AngularImportanceSampler(Sampler):
    """
    Importance sampler for (x, y, t) coordinates.
    
    Each dataset index corresponds to one (x, y, t) location with a num_views by
    num_views angular grid. Sampling probabilities depend on the accumulated loss
    at each location, with higher weights assigned to high-loss locations.
    """
    
    def __init__(self, 
                 dataset_size: int,
                 batch_size: int,
                 importance_ratio: float = 0.0,
                 temperature: float = 1.0,
                 min_weight: float = 0.1,
                 seed: Optional[int] = None,
                 rank: int = 0,
                 world_size: int = 1):
        """
        Args:
            dataset_size: Total number of (x, y, t) samples in the dataset.
            batch_size: Batch size.
            importance_ratio: Fraction of importance samples (0 = uniform, 1 = all importance samples).
            temperature: Softmax temperature (lower values favor high-loss samples more strongly).
            min_weight: Minimum sampling weight per sample.
            seed: Random seed.
            rank: Rank of the current process for DDP.
            world_size: Total number of DDP processes.
        """
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.importance_ratio = importance_ratio
        self.temperature = temperature
        self.min_weight = min_weight
        
        # DDP parameters
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0  # set_epoch uses this value to vary the random order between epochs.
        
        # Store one loss per (x, y, t) location, initially set to the same value.
        self.loss_buffer = torch.ones(dataset_size, dtype=torch.float32)
        self.sample_counts = torch.zeros(dataset_size, dtype=torch.int64)
        
        # A shared seed gives all ranks the same global index sequence.
        self.base_seed = seed if seed is not None else 42
        self.rng = np.random.RandomState(self.base_seed)
        
        # Total number of samples per epoch across all ranks
        self.samples_per_epoch = dataset_size
        # Round up the per-rank sample count so all samples are covered.
        self.num_samples_per_rank = int(np.ceil(dataset_size / world_size))
        # Padded global sample count, divisible by world_size
        self.total_padded = self.num_samples_per_rank * world_size
        
        # Start with uniform sampling weights.
        self.weights = torch.ones(dataset_size, dtype=torch.float32) / dataset_size
        
        print(f"AngularImportanceSampler initialized:")
        print(f"  Dataset size (num (x,y,t) positions): {dataset_size}")
        print(f"  Importance ratio: {importance_ratio}")
        print(f"  Temperature: {temperature}")
        print(f"  Min weight: {min_weight}")
        if world_size > 1:
            print(f"  DDP: rank={rank}, world_size={world_size}")
            print(f"  Samples per rank: {self.num_samples_per_rank}")
    
    def set_epoch(self, epoch: int):
        """Set the current epoch so the random order changes between epochs (DDP)."""
        self.epoch = epoch
    
    def update_losses(self, indices: torch.Tensor, losses: torch.Tensor):
        """
        Update the loss buffer.
        
        The loss at each (x, y, t) location is the mean loss across its views.
        Smooth the updates with an exponential moving average (EMA).
        
        Args:
            indices: Dataset indices of shape (batch_size,) identifying (x, y, t) locations.
            losses: Loss values of shape (batch_size,), one per (x, y, t) location,
                    typically averaged across all views at that location.
        """
        if self.importance_ratio == 0:
            return  # Skip the update when importance sampling is disabled.
        
        # Move the values to the CPU.
        if indices.is_cuda:
            indices = indices.cpu()
        if losses.is_cuda:
            losses = losses.cpu()
        
        # Update the loss buffer with an EMA.
        from config import config
        alpha = config.importance_update_alpha if hasattr(config, 'importance_update_alpha') else 0.9
        self.loss_buffer[indices] = alpha * self.loss_buffer[indices] + (1 - alpha) * losses
        
        # Update the sample counts.
        self.sample_counts[indices] += 1
        
        # Recompute the sampling weights.
        self._update_weights()
    
    def _update_weights(self):
        """Recompute sampling weights from the current loss buffer."""
        if self.importance_ratio == 0:
            # Use uniform sampling only.
            self.weights = torch.ones(self.dataset_size) / self.dataset_size
        else:
            # Normalize the losses.
            losses_norm = self.loss_buffer - self.loss_buffer.min()
            if losses_norm.max() > 0:
                losses_norm = losses_norm / losses_norm.max()
            
            # Apply temperature scaling and compute softmax-style weights.
            importance_scores = torch.exp(losses_norm / self.temperature)
            importance_weights = importance_scores / importance_scores.sum()
            
            # Enforce the minimum weight.
            importance_weights = torch.maximum(
                importance_weights, 
                torch.tensor(self.min_weight / self.dataset_size)
            )
            importance_weights = importance_weights / importance_weights.sum()
            
            # Mix uniform sampling with importance sampling.
            uniform_weights = torch.ones(self.dataset_size) / self.dataset_size
            self.weights = (1 - self.importance_ratio) * uniform_weights + \
                          self.importance_ratio * importance_weights
    
    def __iter__(self):
        """Generate indices for one epoch and shard them across DDP ranks."""
        # All ranks use base_seed + epoch to generate the same global indices.
        epoch_rng = np.random.RandomState(self.base_seed + self.epoch)
        
        if self.importance_ratio == 0:
            # For uniform sampling, shuffle the indices.
            indices = list(range(self.dataset_size))
            epoch_rng.shuffle(indices)
        else:
            # Use importance sampling.
            indices = []
            
            num_samples = self.samples_per_epoch
            
            # Allocate samples between uniform and importance sampling by ratio.
            num_importance = int(num_samples * self.importance_ratio)
            num_uniform = num_samples - num_importance
            
            # Draw the uniform samples.
            if num_uniform > 0:
                uniform_indices = epoch_rng.choice(
                    self.dataset_size, 
                    size=num_uniform, 
                    replace=False
                )
                indices.extend(uniform_indices)
            
            # Draw the importance samples.
            if num_importance > 0:
                weights_np = self.weights.numpy()
                importance_indices = epoch_rng.choice(
                    self.dataset_size,
                    size=num_importance,
                    replace=False,
                    p=weights_np
                )
                indices.extend(importance_indices)
            
            # Shuffle the combined indices.
            epoch_rng.shuffle(indices)
        
        # Shard the indices across DDP ranks.
        if self.world_size > 1:
            # Pad the indices to a multiple of world_size.
            padding_size = self.total_padded - len(indices)
            if padding_size > 0:
                indices += indices[:padding_size]
            # Each rank takes every world_size-th sample, starting at its rank.
            indices = indices[self.rank::self.world_size]
        
        return iter(indices)
    
    def __len__(self):
        if self.world_size > 1:
            return self.num_samples_per_rank
        return self.samples_per_epoch
    
    def get_statistics(self):
        """Return sampling statistics for monitoring."""
        if self.importance_ratio == 0:
            return {
                'sampling_mode': 'uniform',
                'importance_ratio': 0.0
            }
        
        stats = {
            'sampling_mode': 'importance',
            'sampling_unit': '(x,y,t)',
            'importance_ratio': self.importance_ratio,
            'mean_loss': self.loss_buffer.mean().item(),
            'std_loss': self.loss_buffer.std().item(),
            'max_loss': self.loss_buffer.max().item(),
            'min_loss': self.loss_buffer.min().item(),
            'max_weight': self.weights.max().item(),
            'min_weight': self.weights.min().item(),
            'mean_sample_count': self.sample_counts.float().mean().item(),
            'min_sample_count': self.sample_counts.min().item(),
            'max_sample_count': self.sample_counts.max().item(),
        }
        return stats


def create_importance_sampler(dataset, batch_size, importance_ratio=0.0, rank=0, world_size=1):
    """
    Create an importance sampler at the (x, y, t) level.
    
    Args:
        dataset: LightFieldDataset with one (x, y, t) location per sample.
        batch_size: Training batch size.
        importance_ratio: Fraction of importance samples (0 disables importance sampling).
        rank: Rank of the current process for DDP.
        world_size: Total number of DDP processes.
    
    Returns:
        An AngularImportanceSampler, or None when importance_ratio is zero.
    """
    if importance_ratio == 0:
        print("Using uniform sampling (no importance sampling)")
        return None
    
    from config import config
    
    return AngularImportanceSampler(
        dataset_size=len(dataset),
        batch_size=batch_size,
        importance_ratio=importance_ratio,
        temperature=config.importance_temperature if hasattr(config, 'importance_temperature') else 1.0,
        min_weight=config.importance_min_weight if hasattr(config, 'importance_min_weight') else 0.1,
        rank=rank,
        world_size=world_size
    )


# Helper functions
def update_importance_weights(sampler, indices, losses):
    """Update the importance sampling weights if a sampler is available."""
    if sampler is not None and hasattr(sampler, 'update_losses'):
        sampler.update_losses(indices, losses)


def get_importance_statistics(sampler):
    """Return importance sampling statistics if a sampler is available."""
    if sampler is not None and hasattr(sampler, 'get_statistics'):
        return sampler.get_statistics()
    return {'sampling_mode': 'uniform'}