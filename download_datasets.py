#!/usr/bin/env python3
"""
Dataset downloader for TACO and pLitter datasets.
Downloads and prepares datasets for littering detection training.
"""
import os
import requests
import zipfile
import json
from pathlib import Path
import shutil

def create_directories():
    """Create necessary directories for datasets."""
    dirs = ['data', 'data/raw', 'data/processed', 'models', 'results']
    for dir_name in dirs:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
    print("✓ Created directory structure")

def download_taco_dataset():
    """Download TACO dataset from GitHub."""
    print("📥 Downloading TACO dataset...")
    
    # TACO dataset URLs
    urls = {
        'annotations': 'https://github.com/pedropro/TACO/raw/master/data/annotations.json',
        'images_batch_1': 'https://github.com/pedropro/TACO/raw/master/data/batch_1.zip',
        'images_batch_2': 'https://github.com/pedropro/TACO/raw/master/data/batch_2.zip',
        'images_batch_3': 'https://github.com/pedropro/TACO/raw/master/data/batch_3.zip'
    }
    
    taco_dir = Path('data/raw/taco')
    taco_dir.mkdir(parents=True, exist_ok=True)
    
    # Download annotations
    print("  Downloading annotations...")
    response = requests.get(urls['annotations'])
    with open(taco_dir / 'annotations.json', 'wb') as f:
        f.write(response.content)
    
    # Download image batches (smaller batches for testing)
    for batch_name, url in list(urls.items())[1:2]:  # Download only first batch for now
        print(f"  Downloading {batch_name}...")
        response = requests.get(url, stream=True)
        zip_path = taco_dir / f"{batch_name}.zip"
        
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        # Extract zip
        print(f"  Extracting {batch_name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(taco_dir)
        
        # Remove zip file
        zip_path.unlink()
    
    print("✓ TACO dataset downloaded")

def download_sample_images():
    """Download sample litter images for initial testing."""
    print("📥 Downloading sample litter images...")
    
    # Create sample images directory
    sample_dir = Path('data/raw/samples')
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample litter images URLs (public domain)
    sample_urls = [
        'https://images.unsplash.com/photo-1550989460-0adf9ea622e2?w=400&q=80',  # Plastic bottles
        'https://images.unsplash.com/photo-1527515637462-cff94eecc1ac?w=400&q=80',  # Trash bag
        'https://images.unsplash.com/photo-1611273426858-450d8e3c9fce?w=400&q=80',  # Street litter
    ]
    
    for i, url in enumerate(sample_urls):
        try:
            response = requests.get(url)
            with open(sample_dir / f"sample_{i+1}.jpg", 'wb') as f:
                f.write(response.content)
            print(f"  Downloaded sample_{i+1}.jpg")
        except Exception as e:
            print(f"  Failed to download sample {i+1}: {e}")
    
    print("✓ Sample images downloaded")

def create_dataset_config():
    """Create YAML configuration for YOLO training."""
    config = {
        'path': str(Path('data/processed').absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'names': {
            0: 'bottle',
            1: 'can',
            2: 'plastic_bag',
            3: 'paper',
            4: 'cardboard',
            5: 'cigarette',
            6: 'food_wrapper',
            7: 'general_litter'
        }
    }
    
    with open('data/dataset.yaml', 'w') as f:
        import yaml
        yaml.dump(config, f, default_flow_style=False)
    
    print("✓ Created dataset configuration")

def main():
    """Main function to download and prepare datasets."""
    print("🚀 Starting dataset download and preparation...")
    
    create_directories()
    
    try:
        download_taco_dataset()
    except Exception as e:
        print(f"❌ Failed to download TACO dataset: {e}")
        print("📝 Will use sample images for demonstration")
    
    download_sample_images()
    create_dataset_config()
    
    print("\n✅ Dataset preparation complete!")
    print("📁 Directory structure:")
    print("  data/raw/taco/        - TACO dataset")
    print("  data/raw/samples/     - Sample images")
    print("  data/processed/       - Processed YOLO format")
    print("  data/dataset.yaml     - YOLO dataset config")

if __name__ == "__main__":
    main()