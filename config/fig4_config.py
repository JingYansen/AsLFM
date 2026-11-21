import torch
import os
from datetime import datetime

class Config:
    # Experiment name
    exp_name = "your_exp_name"
    
    # Data parameters
    data_path = "your_data_path"
    num_t_stacks = 9
    num_views = 9
    num_uv_views = num_views*num_views  # 15x15
    image_size = (192, 192)  # (x, y)
    
    # ========== Preprocessed data configuration ==========
    use_preprocessed_data =True  # Whether to use preprocessed data
    preprocessed_data_dir = "preprocessed_data"  # Subdirectory for preprocessed data
    preprocess_num_cpus = 10  # Number of CPU cores for preprocessing (0 uses all available cores)
    
    # ========== View configuration ==========
    # view_list =  [112, 113, 128, 127, 126, 111, 96, 97, 98, 99, 114, 129, 144, 143, 142, 141, 140, 125, 110,
    #                95, 80, 81, 82, 83, 84, 85, 100, 115, 130, 145, 160, 159, 158, 157, 156, 155, 154, 139, 124,
    #                109, 94, 79, 64, 65, 66, 67, 68, 69, 70, 71, 86, 101, 116, 131, 146, 161, 175, 174, 173, 172,
    #                171, 170, 169, 153, 138, 123, 108, 93, 78, 63, 49, 50, 51, 52, 53, 54, 55, 117, 187, 107, 37]
    view_list = None
    # Scan pattern parameters
    # scan_X = [0, 1, 2, 2, 2, 1, 0, 0, 1]
    # scan_Y = [2, 2, 2, 1, 0, 0, 0, 1, 1]
    scan_X = [0,0,0,1,2,2,2,1,1]
    scan_Y = [0,1,2,2,2,1,0,0,1]
    # ========== Multi-GPU training configuration ==========
    gpu_ids = [0,3,5,6]
    use_multi_gpu = True
    
    # ========== Temporal sampling configuration ==========
    sampling_mode = 'whole'  # 'staged', 'random', 'whole'
    
    # ========== Staged sampling configuration ==========
    temporal_sampling_schedule = [(50, 1)]
    
    # ========== Random sampling configuration ==========
    random_sampling_rate = 0.02
    
    # ========== Importance sampling configuration ==========
    # Importance sampling gives higher sampling probabilities to (x, y, t) locations with higher loss.
    use_importance_sampling = False  # Whether to enable importance sampling
    importance_ratio = 0.5  # Fraction of importance samples (0 = fully uniform, 1 = fully importance-based)
    importance_temperature = 0.1  # Softmax temperature (lower values focus sampling on high-loss locations)
    importance_min_weight = 0.01  # Minimum sampling weight per sample
    importance_update_alpha = 0.9  # EMA coefficient for the loss buffer
    
    # ========== Model parameters ==========
    hidden_dim = 1024
    num_layers = 6
    
    # ========== Positional encoding (spatial and temporal coordinates only) ==========
    spatial_encoding_L = 6   # Number of encoding frequencies for the spatial dimensions (x, y)
    temporal_encoding_L = 16    # Number of encoding frequencies for the temporal dimension (t)
    
    # ========== Loss function configuration ==========
    l2_coeff = 10  # L2 loss weight. Total loss = L1 + l2_coeff * L2.
    
    # ========== Background suppression configuration ==========
    # When zero-valued background pixels dominate the light-field data, downweight their loss
    # to prevent the network from predicting all zeros.
    omit_background = True  # Whether to suppress background loss
    omit_coeff = 1e-2  # Loss multiplier for background pixels (lower values give them less weight)
    omit_threshold = 1e-6  # Pixels with normalized values below this threshold are considered background.
    
    # ========== Training parameters ==========
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size_per_gpu = 1024  # A smaller batch size may be suitable because each angular sample contains num_views * num_views values.
    learning_rate = 1e-4
    num_epochs = 500
    train_split = 0.95
    save_interval = 1
    
    # ========== Optimizer configuration ==========
    weight_decay = 1e-6
    use_amp = True
    grad_clip = 1.0
    lr_min = 1e-5
    
    # ========== Rendering parameters ==========
    render_batch_size = 1024  # Batch size for rendering
    
    # Data loading parameters
    num_workers_per_gpu = 0  # The angular dataset is fully loaded into memory.
    
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        # Configure the GPUs.
        self._setup_gpu_config()
        
        # Validate the configuration for the selected sampling mode.
        if self.sampling_mode == 'staged':
            total_scheduled_epochs = sum(epochs for epochs, _ in self.temporal_sampling_schedule)
            if total_scheduled_epochs != self.num_epochs:
                print(f"Warning: Total epochs in temporal_sampling_schedule ({total_scheduled_epochs}) "
                      f"doesn't match num_epochs ({self.num_epochs}). Adjusting num_epochs.")
                self.num_epochs = total_scheduled_epochs
        elif self.sampling_mode == 'random':
            print(f"Random sampling mode: {self.random_sampling_rate*100:.1f}% frames per epoch")
        elif self.sampling_mode == 'whole':
            print(f"Whole data mode: using 100% of data for training, validation is subset of training")
        else:
            raise ValueError(f"Invalid sampling_mode: {self.sampling_mode}. Must be 'staged', 'random', or 'whole'")
        
        # Configure the angular views.
        if self.view_list is not None:
            print(f"Using partial views: {len(self.view_list)} out of {self.num_uv_views} views")
            self.view_index_to_uv = {}
            for i, view_idx in enumerate(self.view_list):
                u = view_idx // self.num_views
                v = view_idx % self.num_views
                self.view_index_to_uv[i] = (u, v)
        else:
            self.view_index_to_uv = None
        
        # Print the configuration.
        print("=" * 60)
        print(f"Angular-wise Light Field Neural Representation")
        print(f"Model Input: (x, y, t) coordinates")
        print(f"Model Output: {self.num_views}×{self.num_views} angular views")
        print(f"Using Positional Encoding:")
        print(f"  Spatial (x,y): L={self.spatial_encoding_L}")
        print(f"  Temporal (t):  L={self.temporal_encoding_L}")
        print(f"Network: {self.num_layers} layers x {self.hidden_dim} dims")
        
        # Print the loss function configuration.
        print(f"\nLoss Function: L1 + {self.l2_coeff} * L2")
        if self.omit_background:
            print(f"Background Omit Enabled:")
            print(f"   Threshold: {self.omit_threshold} (0-1 range)")
            print(f"   Coefficient: {self.omit_coeff}")
        
        # Print the preprocessed data configuration.
        if self.use_preprocessed_data:
            print(f"\nUsing Preprocessed Data Mode")
            print(f"   Data will be loaded from: {self.get_preprocessed_path()}")
            import multiprocessing as mp
            available_cpus = mp.cpu_count()
            num_cpus = self.preprocess_num_cpus if self.preprocess_num_cpus > 0 else available_cpus
            print(f"   Preprocessing CPUs: {num_cpus} (available: {available_cpus})")
        else:
            print(f"\nUsing On-the-fly Data Generation Mode")
        
        # Print the GPU configuration.
        if self.use_multi_gpu:
            print(f"\nMULTI-GPU Training Enabled")
            print(f"   Using GPUs: {self.gpu_ids}")
            print(f"   Total batch size: {self.batch_size} ({self.batch_size_per_gpu} x {self.num_gpus})")
        else:
            if self.device == 'cuda':
                print(f"\nSingle GPU Training")
                print(f"   Using GPU: {self.gpu_ids[0] if self.gpu_ids else torch.cuda.current_device()}")
            else:
                print(f"\nCPU Training")
            print(f"   Batch size: {self.batch_size}")
        
        print(f"Learning rate: {self.learning_rate}")
        print(f"Num workers: {self.num_workers}")
        
        # Print the sampling mode.
        if self.sampling_mode == 'staged':
            print("\nUsing STAGED sampling mode:")
            print("Temporal Sampling Schedule:")
            for i, (epochs, ratio) in enumerate(self.temporal_sampling_schedule):
                print(f"  Stage {i+1}: {epochs} epochs with {ratio*100:.0f}% temporal sampling")
        elif self.sampling_mode == 'random':
            print(f"\nUsing RANDOM sampling mode:")
            print(f"  Fixed sampling rate: {self.random_sampling_rate*100:.1f}% per epoch")
            print(f"  Total epochs: {self.num_epochs}")
        else:
            print(f"\nUsing WHOLE data mode:")
            print(f"  Training on 100% of all data")
            print(f"  Validation on {(1-self.train_split)*100:.1f}% subset of training data")
            print(f"  Total epochs: {self.num_epochs}")
        
        # Print the importance sampling configuration.
        if self.use_importance_sampling and self.importance_ratio > 0:
            print(f"\nIMPORTANCE SAMPLING Enabled:")
            print(f"   Sampling unit: (x,y,t) coordinates")
            print(f"   Importance ratio: {self.importance_ratio:.2f} (0=uniform, 1=pure importance)")
            print(f"   Temperature: {self.importance_temperature:.2f}")
            print(f"   Min weight: {self.importance_min_weight:.3f}")
            print(f"   EMA alpha: {self.importance_update_alpha:.2f}")
        elif self.use_importance_sampling:
            print(f"\nImportance sampling configured but disabled (ratio=0)")
        
        if self.use_amp:
            print("Using Automatic Mixed Precision (AMP)")
        print("=" * 60)
        
        # Set the paths.
        self.exp_dir = f"experiments/{self.exp_name}"
        self.checkpoint_dir = f"{self.exp_dir}/checkpoints"
        self.output_dir = f"{self.exp_dir}/outputs"
        self.tensorboard_dir = f"{self.exp_dir}/runs"
    
    def get_preprocessed_path(self):
        """Return the full path to the preprocessed data."""
        from pathlib import Path
        return str(Path(self.data_path) / self.preprocessed_data_dir)
    
    def _setup_gpu_config(self):
        """Configure the GPUs."""
        if not torch.cuda.is_available():
            print("Warning: CUDA not available, using CPU")
            self.device = 'cpu'
            self.gpu_ids = []
            self.use_multi_gpu = False
            self.batch_size = self.batch_size_per_gpu
            self.num_workers = 0
            return
        
        if self.gpu_ids:
            os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, self.gpu_ids))
            print('visible_devices:',os.environ['CUDA_VISIBLE_DEVICES'])
        
        available_gpus = torch.cuda.device_count()
        
        if self.gpu_ids is None or len(self.gpu_ids) == 0:
            self.gpu_ids = list(range(available_gpus))
        
        self.num_gpus = len(self.gpu_ids)
        if self.num_gpus > 1:
            self.use_multi_gpu = True
            self.batch_size = self.batch_size_per_gpu * self.num_gpus
            self.device = f'cuda:{self.gpu_ids[0]}'
            self.num_workers = 0  # Data is already in memory, so no workers are needed.
        else:
            self.use_multi_gpu = False
            self.batch_size = self.batch_size_per_gpu
            self.device = f'cuda:{self.gpu_ids[0]}' if self.gpu_ids else 'cuda'
            self.num_workers = 0

# Create the default configuration instance.
config = Config()