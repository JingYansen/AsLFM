import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class PositionalEncoder:
    """Encode the x, y, and t coordinates."""
    def __init__(self, spatial_L=10, temporal_L=10):
        """
        Args:
            spatial_L: Number of encoding frequencies for the spatial dimensions (x, y).
            temporal_L: Number of encoding frequencies for the temporal dimension (t).
        """
        self.spatial_L = spatial_L
        self.temporal_L = temporal_L

    def __call__(self, x):
        """
        Args:
            x: [batch_size, 3] - (x, y, t)
        Returns:
            encoded: Encoded coordinates with shape [batch_size, encoded_dim].
        """
        # Split the coordinates into their component dimensions.
        x_coord = x[:, 0:1]  # [batch_size, 1]
        y_coord = x[:, 1:2]
        t_coord = x[:, 2:3]
        
        encodings = []
        
        # Encode the spatial dimensions (x, y) using spatial_L.
        for coord in [x_coord, y_coord]:
            encodings.append(coord)
            for i in range(self.spatial_L):
                encodings.append(torch.sin(2**i * torch.pi * coord))
                encodings.append(torch.cos(2**i * torch.pi * coord))
        
        # Encode the temporal dimension (t) using temporal_L.
        encodings.append(t_coord)
        for i in range(self.temporal_L):
            encodings.append(torch.sin(2**i * torch.pi * t_coord))
            encodings.append(torch.cos(2**i * torch.pi * t_coord))
        
        return torch.cat(encodings, dim=-1)


class LightFieldNetwork(nn.Module):
    """Angular-wise Light Field Network
    Map each (x, y, t) coordinate to a num_views by num_views grid of angular intensities.
    """
    def __init__(self, 
                 hidden_dim=256, 
                 num_layers=8, 
                 spatial_encoding_L=10,
                 temporal_encoding_L=10,
                 num_views=15,
                 view_list=None,
                 image_size=(2835, 2049),
                 l2_coeff=10,
                 omit_background=False,
                 omit_coeff=1e-5,
                 omit_threshold=1e-6):
        super().__init__()
        
        self.num_views = num_views
        self.view_list = view_list
        self.image_size = image_size
        self.input_dim = 3  # x, y, t
        
        # Loss function parameters
        self.l2_coeff = l2_coeff
        self.omit_background = omit_background
        self.omit_coeff = omit_coeff
        self.omit_threshold = omit_threshold
        
        # Apply positional encoding to x, y, and t.
        self.encoder = PositionalEncoder(
            spatial_L=spatial_encoding_L,
            temporal_L=temporal_encoding_L
        )
        
        # Compute the encoded dimensions.
        spatial_dim = 2 * (1 + 2 * spatial_encoding_L)  # One encoding each for x and y
        temporal_dim = 1 + 2 * temporal_encoding_L      # One encoding for t
        self.encoding_dim = spatial_dim + temporal_dim
        
        # Build the MLP feature extractor.
        layers = []
        layers.append(nn.Linear(self.encoding_dim, hidden_dim))
        layers.append(nn.LeakyReLU(inplace=True))
        
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU(inplace=True))
        
        self.feature_network = nn.Sequential(*layers)
        
        # Generate a 2D angular grid using convolutions and pixel shuffle.
        # Start with a small feature map and upsample to the target size.
        
        # Choose the initial feature map size.
        self.init_size = 4  # Initial feature map size
        self.num_upsamples = 0
        temp_size = self.init_size
        
        # Compute how many upsampling steps are needed to reach or exceed num_views.
        while temp_size < self.num_views:
            temp_size *= 2
            self.num_upsamples += 1
        
        # Map the hidden features to the initial feature map.
        self.to_image = nn.Sequential(
            nn.Linear(hidden_dim, 256 * self.init_size * self.init_size),
            nn.LeakyReLU(inplace=True)
        )
        
        # Build the upsampling layers.
        upsample_layers = []
        in_channels = 256
        
        for i in range(self.num_upsamples):
            out_channels = max(32, in_channels // 2)
            
            upsample_layers.extend([
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),  # Upsample by a factor of two.
                nn.LeakyReLU(inplace=True)
            ])
            
            in_channels = out_channels
        
        # Use the final convolution to produce a single-channel image.
        upsample_layers.extend([
            nn.Conv2d(in_channels, 1, kernel_size=3, padding=1),
            nn.LeakyReLU() 
        ])
        
        self.upsample_network = nn.Sequential(*upsample_layers)
        
        # Create a mask when view_list is provided.
        if self.view_list is not None:
            self.register_buffer('view_mask', self._create_view_mask())
        else:
            self.view_mask = None
    
    def _create_view_mask(self):
        """Create a mask that marks the valid angular views."""
        mask = torch.zeros(self.num_views, self.num_views, dtype=torch.bool)
        for view_idx in self.view_list:
            u = view_idx // self.num_views
            v = view_idx % self.num_views
            mask[u, v] = True
        return mask
    
    def forward(self, coords):
        """
        Args:
            coords: (x, y, t) coordinates normalized to [0, 1], with shape [batch_size, 3].
        Returns:
            output: Intensities for all views, with shape [batch_size, num_views, num_views].
                   When view_list is provided, only the values inside the mask are valid.
        """
        batch_size = coords.shape[0]
        
        # Apply positional encoding.
        encoded_coords = self.encoder(coords)
        
        # Extract features.
        features = self.feature_network(encoded_coords)
        
        # Reshape the features into the initial feature map.
        image_features = self.to_image(features)
        image_features = image_features.reshape(batch_size, 256, self.init_size, self.init_size)
        
        # Generate the angular view grid through the upsampling network.
        angular_image = self.upsample_network(image_features)
        
        # Crop the grid to exactly num_views by num_views.
        angular_image = angular_image[:, 0, :self.num_views, :self.num_views]
        
        return angular_image
    
    def _compute_weighted_losses(self, predictions, targets):
        """
        Compute L1 and L2 losses with background suppression weights.
        
        When omit_background is True, pixels with ground-truth values below omit_threshold
        have their losses multiplied by omit_coeff to reduce their influence on training.
        
        Args:
            predictions: Flattened predictions.
            targets: Flattened targets.
        
        Returns:
            l1_loss, l2_loss
        """
        if self.omit_background:
            # Use omit_coeff for background pixels (ground truth below the threshold) and 1.0 elsewhere.
            weights = torch.where(
                targets < self.omit_threshold,
                torch.tensor(self.omit_coeff, device=targets.device, dtype=targets.dtype),
                torch.tensor(1.0, device=targets.device, dtype=targets.dtype)
            )
            l1_loss = (weights * torch.abs(predictions - targets)).mean()
            l2_loss = (weights * (predictions - targets) ** 2).mean()
        else:
            l1_loss = F.l1_loss(predictions, targets)
            l2_loss = F.mse_loss(predictions, targets)
        
        return l1_loss, l2_loss
    
    def compute_loss(self, predictions, targets):
        """
        Compute the loss over valid views.
        
        Args:
            predictions: Predicted angular grid with shape [batch_size, num_views, num_views].
            targets: Target angular grid with shape [batch_size, num_views, num_views].
        
        Returns:
            loss: Scalar loss.
        """
        if self.view_mask is not None:
            # Compute the loss only over views inside the mask.
            mask = self.view_mask.unsqueeze(0).expand_as(predictions)
            valid_predictions = predictions[mask]
            valid_targets = targets[mask]
            
            if valid_predictions.numel() == 0:
                return torch.tensor(0.0, device=predictions.device)
            
            l1_loss, l2_loss = self._compute_weighted_losses(valid_predictions, valid_targets)
        else:
            # Compute the loss over all views.
            l1_loss, l2_loss = self._compute_weighted_losses(predictions, targets)
         
        return l1_loss + self.l2_coeff * l2_loss