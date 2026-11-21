import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import numpy as np
import tifffile
from pathlib import Path
from config import config
from tqdm import tqdm
import re
import multiprocessing as mp
from functools import partial
from importance_sampler import create_importance_sampler


def natural_sort_key(path):
    """Return a natural sort key that orders numeric parts by value."""
    filename = path.stem
    numbers = re.findall(r'\d+', filename)
    return [int(num) for num in numbers] if numbers else [filename]


def process_single_stack(stack_info):
    """
    Process a single stack in a worker process.
    
    Args:
        stack_info: tuple of (stack_idx, stack_path, config_dict)
    
    Returns:
        tuple of (all_x, all_y, all_t, all_angular_data) for this stack
    """
    stack_idx, stack_path, config_dict = stack_info
    
    # Recover the required parameters from config_dict.
    num_views = config_dict['num_views']
    image_size = config_dict['image_size']
    scan_X = config_dict['scan_X']
    scan_Y = config_dict['scan_Y']
    view_list = config_dict['view_list']
    
    # Read the stack.
    stack_data = tifffile.imread(stack_path)  # [num_views, height, width]
    
    all_x, all_y, all_t, all_angular_data = [], [], [], []
    
    # Process every time point in the stack.
    for t_offset in tqdm(range(9)):
        absolute_t = stack_idx * 9 + t_offset
        
        # Get the scan pattern for the current time point.
        base_x = scan_X[t_offset]
        base_y = scan_Y[t_offset]
        
        # Generate all valid (x, y) coordinates.
        x_coords = range(base_x, image_size[0], 3)
        y_coords = range(base_y, image_size[1], 3)
        
        for x in x_coords:
            for y in y_coords:
                # Collect all angular views at this (x, y, t) location.
                if view_list is not None:
                    # Use only the specified views.
                    angular_data = np.zeros((num_views, num_views), dtype=np.float32)
                    for frame_idx, view_idx in enumerate(view_list):
                        u = view_idx // num_views
                        v = view_idx % num_views
                        angular_data[u, v] = stack_data[frame_idx, y, x] / 65535.0
                else:
                    # Use all views.
                    angular_data = np.zeros((num_views, num_views), dtype=np.float32)
                    for u in range(num_views):
                        for v in range(num_views):
                            view_idx = u * num_views + v
                            angular_data[u, v] = stack_data[view_idx, y, x] / 65535.0
                
                all_x.append(x)
                all_y.append(y)
                all_t.append(absolute_t)
                all_angular_data.append(angular_data)
    
    return (all_x, all_y, all_t, all_angular_data)


def preprocess_and_save_dataset(data_path, save_dir):
    """
    Preprocess the complete dataset in parallel and save it as tensors.
    Run this function once to reuse the processed data in any training mode.
    """
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE DATASET")
    print("="*60)
    print("This process will generate all coordinate data from tif stacks")
    print("and save them as tensors for faster loading during training.")
    print("="*60 + "\n")
    
    data_dir = Path(data_path)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Find all TIFF files.
    tif_files = sorted(list(data_dir.glob("test_No*.tif")), key=natural_sort_key)
    print(f"Found {len(tif_files)} tif files")
    
    # Determine the number of CPU cores to use.
    num_cpus = config.preprocess_num_cpus if config.preprocess_num_cpus > 0 else mp.cpu_count()
    num_cpus = min(num_cpus, len(tif_files))  # Use at most one worker per file.
    
    print(f"\nUsing {num_cpus} CPU cores for preprocessing")
    print(f"Total available CPUs: {mp.cpu_count()}")
    
    # Build a dictionary of serializable configuration parameters.
    config_dict = {
        'num_views': config.num_views,
        'image_size': config.image_size,
        'scan_X': config.scan_X,
        'scan_Y': config.scan_Y,
        'view_list': config.view_list
    }
    
    # Build the list of stack metadata.
    stack_info_list = [
        (stack_idx, str(tif_files[stack_idx]), config_dict)
        for stack_idx in range(len(tif_files))
    ]
    
    # Process the stacks in parallel.
    if num_cpus > 1:
        print(f"\nProcessing {len(tif_files)} stacks using {num_cpus} processes...")
        with mp.Pool(processes=num_cpus) as pool:
            # Use imap_unordered to report progress as stacks finish.
            results = list(tqdm(
                pool.imap(process_single_stack, stack_info_list),
                total=len(stack_info_list),
                desc="Processing stacks"
            ))
    else:
        print(f"\nProcessing {len(tif_files)} stacks using single process...")
        results = [process_single_stack(info) for info in tqdm(stack_info_list, desc="Processing stacks")]
    
    # Combine the results.
    print("\nMerging results from all processes...")
    all_x, all_y, all_t, all_angular_data = [], [], [], []
    
    for stack_x, stack_y, stack_t, stack_angular in tqdm(results, desc="Merging"):
        all_x.extend(stack_x)
        all_y.extend(stack_y)
        all_t.extend(stack_t)
        all_angular_data.extend(stack_angular)
    
    # Convert the results to tensors.
    print("\nConverting to tensors...")
    x_tensor = torch.tensor(all_x, dtype=torch.float32)
    y_tensor = torch.tensor(all_y, dtype=torch.float32)
    t_tensor = torch.tensor(all_t, dtype=torch.float32)
    angular_tensor = torch.stack([torch.from_numpy(data) for data in all_angular_data])
    
    # Save the tensors.
    print("Saving preprocessed data...")
    torch.save({
        'x': x_tensor,
        'y': y_tensor,
        't': t_tensor,
        'angular_data': angular_tensor,
        'num_samples': len(x_tensor),
        'image_size': config.image_size,
        'num_views': config.num_views,
        'num_t_stacks': config.num_t_stacks,
        'view_list': config.view_list
    }, save_path / 'complete_dataset.pt')
    
    # Compute and print summary statistics.
    total_samples = len(x_tensor)
    memory_gb = (x_tensor.element_size() * x_tensor.nelement() + 
                y_tensor.element_size() * y_tensor.nelement() + 
                t_tensor.element_size() * t_tensor.nelement() + 
                angular_tensor.element_size() * angular_tensor.nelement()) / (1024**3)
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETED!")
    print("="*60)
    print(f"Total samples: {total_samples:,}")
    print(f"Each sample contains {config.num_views}×{config.num_views} angular views")
    print(f"Total tensor memory: {memory_gb:.2f} GB")
    print(f"Saved to: {save_path / 'complete_dataset.pt'}")
    print(f"Processed using {num_cpus} CPU cores")
    print("="*60 + "\n")
    
    return save_path / 'complete_dataset.pt'


def load_preprocessed_dataset(preprocessed_path):
    """Load the preprocessed dataset."""
    print(f"Loading preprocessed data from: {preprocessed_path}")
    data = torch.load(preprocessed_path)
    
    print(f"Loaded {data['num_samples']:,} samples")
    print(f"Image size: {data['image_size']}")
    print(f"Num views: {data['num_views']}")
    
    return data


class LightFieldDataset(Dataset):
    """Angular-wise Light Field Dataset
    Each sample contains all angular data at one (x, y, t) location.
    """
    def __init__(self, tif_stacks=None, temporal_sampling_rate=1.0, 
                 random_sample=False, random_seed=None,
                 preprocessed_data=None, sample_indices=None):
        """
        tif_stacks: List of TIFF stack paths, or None when using preprocessed data.
        temporal_sampling_rate: Fraction of time points to sample, in (0, 1].
        random_sample: Whether to select time points randomly.
        random_seed: Random seed.
        preprocessed_data: Dictionary of preprocessed data, if available.
        sample_indices: Indices to include, used for the training and validation split.
        """
        self.temporal_sampling_rate = temporal_sampling_rate
        self.random_sample = random_sample
        self.current_indices = None  # Track indices for importance sampling.
        
        # Set the random seed.
        if random_seed is not None:
            np.random.seed(random_seed)
        
        if preprocessed_data is not None:
            # Use the preprocessed data.
            self._load_from_preprocessed(preprocessed_data, sample_indices)
        else:
            # Generate data from TIFF files.
            self._generate_samples(tif_stacks)
    
    def _load_from_preprocessed(self, preprocessed_data, sample_indices):
        """Load samples from preprocessed data."""
        print(f"Loading from preprocessed data...")
        
        # Use only the specified sample_indices, if provided.
        if sample_indices is not None:
            self.x = preprocessed_data['x'][sample_indices]
            self.y = preprocessed_data['y'][sample_indices]
            self.t = preprocessed_data['t'][sample_indices]
            self.angular_data = preprocessed_data['angular_data'][sample_indices]
        else:
            self.x = preprocessed_data['x']
            self.y = preprocessed_data['y']
            self.t = preprocessed_data['t']
            self.angular_data = preprocessed_data['angular_data']
        
        # Sample along the time axis.
        if self.temporal_sampling_rate < 1.0:
            unique_t = torch.unique(self.t)
            num_time_points = len(unique_t)
            num_sampled = max(1, int(num_time_points * self.temporal_sampling_rate))
            
            if self.random_sample:
                indices = torch.randperm(num_time_points)[:num_sampled]
            else:
                indices = torch.linspace(0, num_time_points - 1, num_sampled).long()
            
            sampled_t = unique_t[indices]
            
            # Keep only the sampled time points.
            mask = torch.zeros(len(self.t), dtype=torch.bool)
            for t_val in sampled_t:
                mask |= (self.t == t_val)
            
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.t = self.t[mask]
            self.angular_data = self.angular_data[mask]
            
            sampling_type = "Random" if self.random_sample else "Uniform"
            print(f"{sampling_type} temporal sampling: using {len(sampled_t)}/{num_time_points} time points")
        
        print(f"Dataset loaded: {len(self.x):,} samples")
        memory_gb = (self.x.element_size() * self.x.nelement() + 
                    self.y.element_size() * self.y.nelement() + 
                    self.t.element_size() * self.t.nelement() + 
                    self.angular_data.element_size() * self.angular_data.nelement()) / (1024**3)
        print(f"Total tensor memory: {memory_gb:.2f} GB")
    
    def _generate_samples(self, tif_stacks):
        """Generate all (x, y, t) samples and their corresponding angular views."""
        print(f"Generating angular-wise samples...")
        
        all_x, all_y, all_t, all_angular_data = [], [], [], []
        
        # Collect metadata for all time points.
        time_point_info = []
        for stack_idx in range(len(tif_stacks)):
            for t_offset in range(9):
                absolute_t = stack_idx * 9 + t_offset
                time_point_info.append((stack_idx, t_offset, absolute_t))
        
        # Sparsely sample the time axis.
        if self.temporal_sampling_rate < 1.0:
            num_time_points = len(time_point_info)
            num_sampled = max(1, int(num_time_points * self.temporal_sampling_rate))
            
            if self.random_sample:
                indices = np.random.choice(num_time_points, num_sampled, replace=False)
                indices = np.sort(indices)
            else:
                indices = np.linspace(0, num_time_points - 1, num_sampled, dtype=int)
            
            sampled_time_points = [time_point_info[i] for i in indices]
            sampling_type = "Random" if self.random_sample else "Uniform"
            print(f"{sampling_type} temporal sampling: using {len(sampled_time_points)}/{len(time_point_info)} time points")
        else:
            sampled_time_points = time_point_info
        
        # Group sampled time points by stack.
        stack_time_points = {}
        for stack_idx, t_offset, absolute_t in sampled_time_points:
            if stack_idx not in stack_time_points:
                stack_time_points[stack_idx] = []
            stack_time_points[stack_idx].append((t_offset, absolute_t))
        
        # Process each stack.
        for stack_idx in tqdm(sorted(stack_time_points.keys()), desc="Processing stacks"):
            stack_path = tif_stacks[stack_idx]
            stack_data = tifffile.imread(stack_path)  # [num_views, height, width]
            
            for t_offset, absolute_t in stack_time_points[stack_idx]:
                # Get the scan pattern for the current time point.
                base_x = config.scan_X[t_offset]
                base_y = config.scan_Y[t_offset]
                
                # Generate all valid (x, y) coordinates.
                x_coords = range(base_x, config.image_size[0], 3)
                y_coords = range(base_y, config.image_size[1], 3)
                
                for x in x_coords:
                    for y in y_coords:
                        # Collect all angular views at this (x, y, t) location.
                        if config.view_list is not None:
                            # Use only the specified views.
                            angular_data = np.zeros((config.num_views, config.num_views), dtype=np.float32)
                            for frame_idx, view_idx in enumerate(config.view_list):
                                u = view_idx // config.num_views
                                v = view_idx % config.num_views
                                angular_data[u, v] = stack_data[frame_idx, y, x] / 65535.0
                        else:
                            # Use all views.
                            angular_data = np.zeros((config.num_views, config.num_views), dtype=np.float32)
                            for u in range(config.num_views):
                                for v in range(config.num_views):
                                    view_idx = u * config.num_views + v
                                    angular_data[u, v] = stack_data[view_idx, y, x] / 65535.0
                        
                        all_x.append(x)
                        all_y.append(y)
                        all_t.append(absolute_t)
                        all_angular_data.append(angular_data)
        
        # Convert the results to tensors.
        self.x = torch.tensor(all_x, dtype=torch.float32)
        self.y = torch.tensor(all_y, dtype=torch.float32)
        self.t = torch.tensor(all_t, dtype=torch.float32)
        self.angular_data = torch.stack([torch.from_numpy(data) for data in all_angular_data])
        
        print(f"Generated {len(self.x):,} angular samples")
        print(f"Each sample contains {config.num_views}×{config.num_views} angular views")
        
        if config.view_list is not None:
            print(f"Using {len(config.view_list)} out of {config.num_views*config.num_views} views")
        
        memory_gb = (self.x.element_size() * self.x.nelement() + 
                    self.y.element_size() * self.y.nelement() + 
                    self.t.element_size() * self.t.nelement() + 
                    self.angular_data.element_size() * self.angular_data.nelement()) / (1024**3)
        print(f"Total tensor memory: {memory_gb:.2f} GB")
    
    def __len__(self):
        return len(self.x)
    
    def set_current_indices(self, indices):
        """Store the original indices for the current batch for importance sampling."""
        self.current_indices = indices
    
    def __getitem__(self, idx):
        return (
            self.x[idx],
            self.y[idx],
            self.t[idx],
            self.angular_data[idx]  # [num_views, num_views]
        )


def get_dataloaders(data_path, batch_size=4096, train_split=0.8, num_workers=0, 
                   temporal_sampling_rate=1.0, random_sample=False, 
                   val_random_seed=42, rank=0, world_size=1, use_ddp=False,
                   whole_data_mode=False, use_importance_sampling=False,
                   importance_ratio=0.0):
    """
    Create training and validation data loaders for the angular model.
    
    Args:
        data_path: Dataset path.
        batch_size: Batch size.
        train_split: Fraction of samples assigned to training.
        num_workers: Number of data loader workers (zero by default for the angular model).
        temporal_sampling_rate: Fraction of time points to sample.
        random_sample: Whether to select time points randomly.
        val_random_seed: Random seed for the validation set.
        rank: Rank of the current process for DDP.
        world_size: Total number of DDP processes.
        use_ddp: Whether to use distributed data parallelism.
        whole_data_mode: Whether to train on the full dataset.
        use_importance_sampling: Whether to use importance sampling.
        importance_ratio: Fraction of importance samples.
    """
    # Check whether preprocessed data is enabled.
    if config.use_preprocessed_data:
        preprocessed_path = Path(config.get_preprocessed_path()) / 'complete_dataset.pt'
        
        # Generate the preprocessed files if they are missing.
        if not preprocessed_path.exists():
            if rank == 0:  # Generate files in the main process only.
                print(f"\nPreprocessed data not found at: {preprocessed_path}")
                print("Generating preprocessed data now...")
                preprocess_and_save_dataset(data_path, config.get_preprocessed_path())
            
            # In DDP mode, wait for the main process to finish.
            if use_ddp:
                import torch.distributed as dist
                dist.barrier()
        
        # Load the preprocessed data.
        preprocessed_data = load_preprocessed_dataset(preprocessed_path)
        
        # Split the training and validation indices.
        total_samples = preprocessed_data['num_samples']
        
        if whole_data_mode:
            # In whole-data mode, train on all samples and validate on the trailing subset.
            train_indices = torch.arange(total_samples)
            split_idx = int(total_samples * train_split)
            val_indices = torch.arange(split_idx, total_samples)
        else:
            # In standard mode, use disjoint training and validation sets.
            split_idx = int(total_samples * train_split)
            train_indices = torch.arange(split_idx)
            val_indices = torch.arange(split_idx, total_samples)
        
        # Create the datasets.
        train_dataset = LightFieldDataset(
            preprocessed_data=preprocessed_data,
            sample_indices=train_indices,
            temporal_sampling_rate=temporal_sampling_rate,
            random_sample=random_sample,
            random_seed=None
        )
        
        val_dataset = LightFieldDataset(
            preprocessed_data=preprocessed_data,
            sample_indices=val_indices,
            temporal_sampling_rate=temporal_sampling_rate,
            random_sample=random_sample,
            random_seed=val_random_seed
        )
    else:
        # Generate samples directly from TIFF files when preprocessing is disabled.
        data_dir = Path(data_path)
        tif_files = sorted(list(data_dir.glob("test_No*.tif")), key=natural_sort_key)
        
        if whole_data_mode:
            train_files = tif_files
            split_idx = int(len(tif_files) * train_split)
            val_files = tif_files[split_idx:]
        else:
            split_idx = int(len(tif_files) * train_split)
            train_files = tif_files[:split_idx]
            val_files = tif_files[split_idx:]
        
        # Create the datasets.
        train_dataset = LightFieldDataset(
            train_files,
            temporal_sampling_rate=temporal_sampling_rate,
            random_sample=random_sample,
            random_seed=None
        )
        
        val_dataset = LightFieldDataset(
            val_files,
            temporal_sampling_rate=temporal_sampling_rate,
            random_sample=random_sample,
            random_seed=val_random_seed
        )
    
    # Create the samplers.
    importance_sampler = None
    
    if use_ddp:
        if use_importance_sampling and importance_ratio > 0:
            # Use an importance sampler that supports sharding in DDP mode.
            importance_sampler = create_importance_sampler(
                train_dataset,
                batch_size,
                importance_ratio=importance_ratio,
                rank=rank,
                world_size=world_size
            )
            train_sampler = importance_sampler
        else:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=42
            )
        
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
        train_shuffle = False
        val_shuffle = False
    else:
        # Importance sampling is also available with one GPU or a CPU.
        if use_importance_sampling and importance_ratio > 0:
            # Create the importance sampler.
            importance_sampler = create_importance_sampler(
                train_dataset, 
                batch_size,
                importance_ratio=importance_ratio
            )
            train_sampler = importance_sampler
            train_shuffle = False  # Let the importance sampler control the order.
        else:
            train_sampler = None
            train_shuffle = True
        
        val_sampler = None
        val_shuffle = False
    
    # Create the data loaders.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size if not use_ddp else batch_size // world_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size if not use_ddp else batch_size // world_size,
        shuffle=val_shuffle,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, importance_sampler