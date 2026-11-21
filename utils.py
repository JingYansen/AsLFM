import torch
import os
import shutil
from pathlib import Path
from config import config

def create_directories():
    """Create the required directories."""
    directories = [
        config.exp_dir,
        config.checkpoint_dir, 
        config.output_dir,
        config.tensorboard_dir
    ]
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    # Save the current configuration to the experiment directory.
    save_config_to_exp_dir()

def save_config_to_exp_dir():
    """Save the configuration to the experiment directory."""
    config_file = Path("config.py")
    if config_file.exists():
        # Copy the configuration file to the experiment directory.
        shutil.copy(config_file, Path(config.exp_dir) / "config.py")
        print(f"Configuration saved to {config.exp_dir}/config.py")
    
    # Also save the configuration parameters to a text file.
    config_summary = Path(config.exp_dir) / "config_summary.txt"
    with open(config_summary, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("ANGULAR-WISE LIGHT FIELD NEURAL REPRESENTATION\n")
        f.write("Configuration Summary\n")
        f.write("=" * 60 + "\n\n")
        
        # Group configuration parameters by category.
        f.write("## Experiment Settings\n")
        f.write(f"  exp_name: {config.exp_name}\n")
        f.write(f"  exp_dir: {config.exp_dir}\n\n")
        
        f.write("## Model Architecture\n")
        f.write(f"  Model Type: Angular-wise (input: x,y,t -> output: {config.num_views}×{config.num_views})\n")
        f.write(f"  hidden_dim: {config.hidden_dim}\n")
        f.write(f"  num_layers: {config.num_layers}\n")
        f.write(f"  spatial_encoding_L: {config.spatial_encoding_L}\n")
        f.write(f"  temporal_encoding_L: {config.temporal_encoding_L}\n\n")
        
        f.write("## Data Configuration\n")
        f.write(f"  data_path: {config.data_path}\n")
        f.write(f"  num_views: {config.num_views}\n")
        f.write(f"  image_size: {config.image_size}\n")
        f.write(f"  num_t_stacks: {config.num_t_stacks}\n")
        if config.view_list:
            f.write(f"  view_list: {len(config.view_list)} views out of {config.num_views**2}\n")
        f.write("\n")
        
        f.write("## Training Configuration\n")
        f.write(f"  sampling_mode: {config.sampling_mode}\n")
        f.write(f"  num_epochs: {config.num_epochs}\n")
        f.write(f"  batch_size: {config.batch_size}\n")
        f.write(f"  learning_rate: {config.learning_rate}\n")
        f.write(f"  train_split: {config.train_split}\n")
        f.write(f"  use_amp: {config.use_amp}\n")
        f.write(f"  grad_clip: {config.grad_clip}\n")
        f.write("\n")
        
        f.write("## Importance Sampling Configuration\n")
        f.write(f"  use_importance_sampling: {config.use_importance_sampling}\n")
        f.write(f"  importance_ratio: {config.importance_ratio}\n")
        f.write(f"  importance_temperature: {config.importance_temperature}\n")
        f.write(f"  importance_min_weight: {config.importance_min_weight}\n")
        f.write(f"  importance_update_alpha: {config.importance_update_alpha}\n")
        f.write(f"  sampling_unit: (x,y,t) coordinates\n")
        f.write("\n")
        
        f.write("## GPU Configuration\n")
        f.write(f"  use_multi_gpu: {config.use_multi_gpu}\n")
        f.write(f"  gpu_ids: {config.gpu_ids}\n")
        if hasattr(config, 'num_gpus'):
            f.write(f"  num_gpus: {config.num_gpus}\n")
        f.write("\n")
        
        # Save any remaining attributes.
        f.write("## All Configuration Attributes\n")
        for attr in sorted(dir(config)):
            if not attr.startswith('_') and not callable(getattr(config, attr)):
                f.write(f"  {attr}: {getattr(config, attr)}\n")
    
    print(f"Config summary saved to {config_summary}")

def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save a checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'model_type': 'angular-wise',
        'input_dims': 3,  # x, y, t
        'output_dims': (config.num_views, config.num_views),
        'config': {attr: getattr(config, attr) for attr in dir(config) 
                  if not attr.startswith('_') and not callable(getattr(config, attr))}
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(model, filepath, device, optimizer=None):
    """Load a checkpoint."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device)
    
    # Handle state dictionaries from DDP models.
    state_dict = checkpoint['model_state_dict']
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('module.'):
            new_key = key[7:]  # Remove the 'module.' prefix.
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value
    
    model.load_state_dict(new_state_dict)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded: {filepath}")
    print(f"Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.6f}")
    
    if 'model_type' in checkpoint:
        print(f"Model type: {checkpoint['model_type']}")
    
    if 'output_dims' in checkpoint:
        print(f"Output dimensions: {checkpoint['output_dims']}")
    
    return checkpoint

def count_parameters(model):
    """Count the model parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def print_model_summary(model):
    """Print the model summary."""
    total_params = count_parameters(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    
    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    print(f"Model Type: Angular-wise Light Field Network")
    print(f"Input: (x, y, t) coordinates")
    print(f"Output: {config.num_views}×{config.num_views} angular views")
    print("-"*60)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {non_trainable_params:,}")
    print(f"Model Size: {total_params * 4 / (1024**2):.2f} MB (assuming float32)")
    print("="*60 + "\n")
    
    return total_params

def calculate_flops(model, batch_size=1):
    """Estimate the number of floating-point operations (FLOPs)."""
    # Use a simplified estimate.
    # The actual FLOP count depends on the operations performed.
    
    total_params = count_parameters(model)
    
    # Approximate each parameter as one multiplication and one addition in the forward pass.
    # This gives only a rough estimate.
    forward_flops = total_params * 2 * batch_size
    
    print(f"Estimated FLOPs per forward pass:")
    print(f"  Batch size {batch_size}: {forward_flops:,} FLOPs")
    print(f"  Per sample: {forward_flops/batch_size:,} FLOPs")
    print(f"Note: This is a rough estimation. Actual FLOPs may vary.")
    
    return forward_flops

def get_memory_usage():
    """Report current GPU memory usage."""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        memory_info = {}
        
        for i in range(device_count):
            torch.cuda.set_device(i)
            allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
            cached = torch.cuda.memory_reserved(i) / (1024**3)  # GB
            total = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
            
            memory_info[i] = {
                'allocated': allocated,
                'cached': cached,
                'total': total,
                'free': total - allocated
            }
            
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Cached: {cached:.2f} GB")
            print(f"  Total: {total:.2f} GB")
            print(f"  Free: {total - allocated:.2f} GB")
        
        return memory_info
    else:
        print("CUDA not available")
        return None

def clear_gpu_cache():
    """Clear the GPU cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU cache cleared")
        get_memory_usage()

def set_random_seed(seed=42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Use deterministic cuDNN behavior.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")

def format_time(seconds):
    """Format seconds as a human-readable duration."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"