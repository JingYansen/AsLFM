import torch
import numpy as np
from pathlib import Path
import tifffile
from tqdm import tqdm
import sys
import importlib.util

class LightFieldRenderer:
    def __init__(self, model_path, device='cuda', config_path=None):
        """
        Initialize the angular-wise renderer.
        
        Args:
            model_path: Path to the model checkpoint.
            device: Device to use ('cuda' or 'cpu').
            config_path: Path to config.py, or None to use the configuration in the current directory.
        """
        self.device = device
        
        # Load the configuration file.
        if config_path is not None:
            self.config = self._load_config_from_path(config_path)
            print(f"Loaded config from: {config_path}")
        else:
            from config import config as default_config
            self.config = default_config
            print("Using default config from current directory")
        
        # Import the model module.
        from model import LightFieldNetwork
        
        # Load the model.
        self.model = LightFieldNetwork(
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            spatial_encoding_L=self.config.spatial_encoding_L,
            temporal_encoding_L=self.config.temporal_encoding_L,
            num_views=self.config.num_views,
            view_list=self.config.view_list,
            image_size=self.config.image_size,
            l2_coeff=getattr(self.config, 'l2_coeff', 10),
            omit_background=getattr(self.config, 'omit_background', False),
            omit_coeff=getattr(self.config, 'omit_coeff', 1e-5),
            omit_threshold=getattr(self.config, 'omit_threshold', 1e-6),
        )
        self._load_checkpoint(self.model, model_path, self.device)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model: Angular-wise Light Field Network")
        print(f"Input: (x, y, t) coordinates")
        print(f"Output: {self.config.num_views}×{self.config.num_views} angular views")
        print(f"Positional Encoding:")
        print(f"  Spatial (x,y): L={self.config.spatial_encoding_L}")
        print(f"  Temporal (t):  L={self.config.temporal_encoding_L}")
        
        if hasattr(self.config, 'view_list') and self.config.view_list:
            print(f"Using {len(self.config.view_list)} out of {self.config.num_views*self.config.num_views} views")
        
    def _load_config_from_path(self, config_path):
        """Load the configuration module from the specified path."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        # Import the configuration module dynamically.
        spec = importlib.util.spec_from_file_location("config", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
        
        return config_module.config
    
    def _load_checkpoint(self, model, filepath, device):
        """Load a checkpoint, including those saved during multi-GPU training."""
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")
        
        checkpoint = torch.load(filepath, map_location=device)
        
        # Get the state dictionary.
        state_dict = checkpoint['model_state_dict']
        
        # Handle the 'module.' prefix in models saved with DataParallel.
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('module.'):
                new_key = key[7:]
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        
        # Load the processed state dictionary.
       
        model.load_state_dict(new_state_dict)
        
        print(f"Checkpoint loaded: {filepath}")
        print(f"Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.6f}")
        
        if any(key.startswith('module.') for key in state_dict.keys()):
            print("Note: Loaded checkpoint from multi-GPU training")
        
    def normalize_coordinates(self, x, y, t):
        """Normalize the x, y, and t coordinates to [0, 1]."""
        x_norm = x / (self.config.image_size[0] - 1)
        y_norm = y / (self.config.image_size[1] - 1)
        t_norm = t / (self.config.num_t_stacks * 9 - 1)
        
        coords = torch.stack([x_norm, y_norm, t_norm], dim=-1)
        return coords.to(self.device)
    
    def render_full_frame(self, u, v, t, upsample_ratio=1):
        """Render a full frame for a specified angular view and time.
        
        Args:
            u: Angular coordinate u.
            v: Angular coordinate v.
            t: Time point.
            upsample_ratio: Upsampling factor (default: 1). Values above 1 increase the image resolution.
        """
        width, height = self.config.image_size
        
        # Apply the upsampling factor.
        if upsample_ratio > 1:
            render_width = width * upsample_ratio
            render_height = height * upsample_ratio
            print(f"Upsampling: {width}x{height} -> {render_width}x{render_height} (ratio: {upsample_ratio})")
        else:
            render_width = width
            render_height = height
        
        # Generate all spatial coordinates.
        x_coords = torch.linspace(0, width - 1, render_width, device=self.device).float()
        y_coords = torch.linspace(0, height - 1, render_height, device=self.device).float()
        X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')
        
        x_flat = X.flatten()
        y_flat = Y.flatten()
        t_flat = torch.full_like(x_flat, t)
        
        # Process coordinates in batches.
        batch_size = self.config.render_batch_size
        result = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(x_flat), batch_size), desc=f'Rendering (u={u}, v={v}, t={t}, upsample={upsample_ratio})'):
                batch_x = x_flat[i:i+batch_size]
                batch_y = y_flat[i:i+batch_size]
                batch_t = t_flat[i:i+batch_size]
                
                coords = self.normalize_coordinates(batch_x, batch_y, batch_t)
                
                # Get the outputs for all views.
                angular_output = self.model(coords)  # [batch, num_views, num_views]
                
                # Extract the requested view.
                batch_result = angular_output[:, u, v]
                result.append(batch_result.cpu())
        
        # Reshape the output into an image and convert it back to 16-bit.
        full_frame = torch.cat(result).reshape(render_width, render_height)
        full_frame_np = full_frame.numpy().transpose()
        full_frame_16bit = np.clip(full_frame_np * 65535, 0, 65535).astype(np.uint16)
        return full_frame_16bit
    
    def render_all_views_single_point(self, x, y, t):
        """Render all views at one spatial point for debugging."""
        x_tensor = torch.tensor([x], dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor([y], dtype=torch.float32, device=self.device)
        t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
        
        coords = self.normalize_coordinates(x_tensor, y_tensor, t_tensor)
        
        with torch.no_grad():
            angular_output = self.model(coords)  # [1, num_views, num_views]
        
        return angular_output[0].cpu().numpy()  # [num_views, num_views]
    
    def render_sequence(self, u, v, t_start, t_end, output_dir=None, upsample_ratio=1):
        """Render a time series.
        
        Args:
            u: Angular coordinate u.
            v: Angular coordinate v.
            t_start: Start time point.
            t_end: End time point.
            output_dir: Output directory.
            upsample_ratio: Upsampling factor (default: 1).
        """
        if output_dir is None:
            output_dir = f"{self.config.output_dir}/cv"
           
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for t in range(t_start, t_end):
            frame = self.render_full_frame(u, v, t, upsample_ratio=upsample_ratio)
            filename = output_path / f"u_{u:02d}_v_{v:02d}_t_{t:04d}_upsample_{upsample_ratio}.tif"
            tifffile.imwrite(filename, frame)
            print(f"Saved: {filename}")
    
    def render_all_views_at_time(self, t, output_dir=None, upsample_ratio=1, epoch = None):
        """Render all views at a given time using batched inference.
        
        Args:
            t: Time point.
            output_dir: Output directory.
            upsample_ratio: Upsampling factor (default: 1).
        """
        if output_dir is None:
            output_dir = f"{self.config.output_dir}/all_views"
          
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        width, height = self.config.image_size
        
        # Apply the upsampling factor.
        if upsample_ratio > 1:
            render_width = width * upsample_ratio
            render_height = height * upsample_ratio
            print(f"Upsampling: {width}x{height} -> {render_width}x{render_height} (ratio: {upsample_ratio})")
        else:
            render_width = width
            render_height = height
        
        # Generate all spatial coordinates.
        x_coords = torch.linspace(0, width - 1, render_width, device=self.device).float()
        y_coords = torch.linspace(0, height - 1, render_height, device=self.device).float()
        X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')
        
        x_flat = X.flatten()
        y_flat = Y.flatten()
        t_flat = torch.full_like(x_flat, t)
        
        # Process coordinates in batches and collect all views.
        batch_size = self.config.render_batch_size
        all_angular_outputs = []
        
        print(f"Rendering all views at t={t} with {render_width}x{render_height} resolution...")
        with torch.no_grad():
            for i in tqdm(range(0, len(x_flat), batch_size), desc='Processing batches'):
                batch_x = x_flat[i:i+batch_size]
                batch_y = y_flat[i:i+batch_size]
                batch_t = t_flat[i:i+batch_size]
                
                coords = self.normalize_coordinates(batch_x, batch_y, batch_t)
                
                # Get the outputs for all views.
                angular_output = self.model(coords)  # [batch, num_views, num_views]
                all_angular_outputs.append(angular_output.cpu())
        
        # Combine all batches.
        full_angular = torch.cat(all_angular_outputs, dim=0)  # [width*height, num_views, num_views]
        
        # Save each view.
        all_views = []
        print("Saving individual views...")
        for u in tqdm(range(self.config.num_views), desc='Saving views'):
            for v in range(self.config.num_views):
                # Check whether this view appears in view_list.
                if hasattr(self.config, 'view_list') and self.config.view_list:
                    view_idx = u * self.config.num_views + v
                    if view_idx not in self.config.view_list:
                        continue
                
                # Extract this view and reshape it into an image.
                view_data = full_angular[:, u, v].reshape(render_width, render_height)
                view_np = view_data.numpy().transpose()
                view_16bit = np.clip(view_np * 65535.0, 0, 65535).astype(np.uint16)
                all_views.append(view_16bit)

                # filename = output_path / f"t_{t:04d}_u_{u:02d}_v_{v:02d}_upsample_{upsample_ratio}.tif"
                # tifffile.imwrite(filename, view_16bit)
        all_views = np.array(all_views)
        filename = output_path / f"test_No{t}.tif"
        tifffile.imwrite(filename, all_views)
        print(f"All views saved to: {output_path}")
    
    
    def benchmark(self, num_samples=100):
        """Benchmark rendering performance."""
        import time
        
        print(f"\nRunning benchmark with {num_samples} samples...")
        
        # Generate random coordinates.
        x = torch.rand(num_samples, device=self.device) * (self.config.image_size[0] - 1)
        y = torch.rand(num_samples, device=self.device) * (self.config.image_size[1] - 1)
        t = torch.rand(num_samples, device=self.device) * (self.config.num_t_stacks * 9 - 1)
        
        coords = self.normalize_coordinates(x, y, t)
        
        # Warm up the model.
        with torch.no_grad():
            for _ in range(10):
                _ = self.model(coords)
        
        # Measure the runtime.
        torch.cuda.synchronize() if 'cuda' in str(self.device) else None
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(100):
                output = self.model(coords)
        
        torch.cuda.synchronize() if 'cuda' in str(self.device) else None
        end_time = time.time()
        
        elapsed = end_time - start_time
        samples_per_second = (num_samples * 100) / elapsed
        
        print(f"Benchmark results:")
        print(f"  Time for 100 iterations: {elapsed:.3f}s")
        print(f"  Samples per second: {samples_per_second:.0f}")
        print(f"  Each sample generates {self.config.num_views}×{self.config.num_views} = {self.config.num_views**2} values")
        print(f"  Total values per second: {samples_per_second * self.config.num_views**2:.0f}")


def main():
    # for e in range(0,500,10):
    e=400
    """Example usage."""
    exp_name = "your_exp_name"
    config_path = f"experiments/{exp_name}/config.py"
    model_path = f"experiments/{exp_name}/checkpoints/checkpoint_epoch_"+str(e)+".pth"
    print('epoch:',e)
    renderer = LightFieldRenderer(
        model_path=model_path,
        device='cuda:0',
        config_path=config_path
    )
    
    # Print GPU information.
    if 'cuda' in renderer.device:
        gpu_id = int(renderer.device.split(':')[1]) if ':' in renderer.device else 0
        print(f"Rendering on GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
        total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3)
        allocated_memory = torch.cuda.memory_allocated(gpu_id) / (1024**3)
        print(f"GPU memory: {allocated_memory:.2f}/{total_memory:.2f} GB allocated")
    
    # # Test all views at a single point.
    # print("\nTesting single point angular output...")
    # angular_views = renderer.render_all_views_single_point(
    #     x=renderer.config.image_size[0]//2, 
    #     y=renderer.config.image_size[1]//2, 
    #     t=9
    # )
    # print(f"Angular output shape: {angular_views.shape}")
    # print(f"Min value: {angular_views.min():.4f}, Max value: {angular_views.max():.4f}")
    
    # Run the performance benchmark.
    renderer.benchmark()
    
    # Render sparse views for a quick preview.
    # print("\nRendering sparse views for quick preview...")
    # renderer.render_sparse_views(t=9, upsample_ratio=2)  # Upsample by a factor of two.
    
    # Render a time series.
    print("\nRendering time sequence...")
    renderer.render_sequence(u=4, v=4, t_start=0, t_end=9*9, upsample_ratio=1)
    
    # Render all views efficiently in batches.
    # print("\nRendering all views at t=9...")
    # for i in range(9*9):
    #     renderer.render_all_views_at_time(t=i, upsample_ratio=1,epoch = e)

if __name__ == "__main__":
    main()