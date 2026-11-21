"""
Standalone data preprocessing script

Usage:
    python preprocess_data.py

This script:
    - Reads all TIFF files.
    - Generates the full set of (x, y, t) coordinates and their corresponding angular data.
    - Saves the data as tensors for faster loading during training.

Run this script once to reuse the preprocessed data in any training mode.
"""

import torch
from pathlib import Path
from config import config
from dataset import preprocess_and_save_dataset


def main():
    print("\n" + "="*70)
    print(" "*20 + "DATA PREPROCESSING SCRIPT")
    print("="*70)
    print("\nThis script will preprocess all tif stacks and save them as tensors.")
    print("After preprocessing, training will be much faster as data loading is")
    print("eliminated. The preprocessed data can be reused for all training modes.")
    print("\n" + "="*70 + "\n")
    
    # Display the configuration.
    print("Configuration:")
    print(f"  Data path: {config.data_path}")
    print(f"  Preprocessed data will be saved to: {config.get_preprocessed_path()}")
    print(f"  Image size: {config.image_size}")
    print(f"  Number of views: {config.num_views} x {config.num_views}")
    print(f"  Number of time stacks: {config.num_t_stacks}")
    
    if config.view_list is not None:
        print(f"  Using {len(config.view_list)} out of {config.num_views**2} views")
    else:
        print(f"  Using all {config.num_views**2} views")
    
    print("\n" + "="*70 + "\n")
    
    
    
    # Run preprocessing.
    try:
        save_path = preprocess_and_save_dataset(
            config.data_path,
            config.get_preprocessed_path()
        )
        
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print("\nPreprocessed data has been saved successfully.")
        print(f"Location: {save_path}")
        print("\nYou can now run training with use_preprocessed_data=True in config.py")
        print("to utilize this preprocessed data for faster training.")
        print("\n" + "="*70 + "\n")
        
    except Exception as e:
        print("\n" + "="*70)
        print("ERROR!")
        print("="*70)
        print(f"\nAn error occurred during preprocessing: {str(e)}")
        print("\nPlease check:")
        print("  1. The data_path in config.py is correct")
        print("  2. All tif files are accessible")
        print("  3. You have enough disk space")
        print("  4. You have write permissions to the output directory")
        print("\n" + "="*70 + "\n")
        raise


if __name__ == "__main__":
    main()