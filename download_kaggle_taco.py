#!/usr/bin/env python3
"""
Download and prepare the real TACO dataset from Kaggle.
Use this for production-quality littering detection.
"""
import os
import json
import shutil
import requests
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def setup_kaggle():
    """Instructions for setting up Kaggle API."""
    print("🔧 Kaggle API Setup Required")
    print("=" * 35)
    print()
    print("To download the TACO dataset from Kaggle, you need:")
    print()
    print("1. Install Kaggle API:")
    print("   pip install kaggle")
    print()
    print("2. Create Kaggle account and get API key:")
    print("   - Go to https://kaggle.com/account")
    print("   - Create new API token")
    print("   - Download kaggle.json")
    print()
    print("3. Place kaggle.json in:")
    print("   ~/.kaggle/kaggle.json")
    print("   chmod 600 ~/.kaggle/kaggle.json")
    print()
    print("4. Then run this script again")
    print()
    print("Alternatively, manual download:")
    print("1. Visit: https://www.kaggle.com/datasets/kneroma/tacotrashdataset/data")
    print("2. Download the dataset")
    print("3. Extract to data/raw/kaggle_taco/")

def download_taco_kaggle():
    """Download TACO dataset from Kaggle."""
    try:
        import kaggle
        print("📥 Downloading TACO dataset from Kaggle...")
        
        # Create download directory
        download_dir = Path('data/raw/kaggle_taco')
        download_dir.mkdir(parents=True, exist_ok=True)
        
        # Download dataset
        kaggle.api.dataset_download_files(
            'kneroma/tacotrashdataset',
            path=str(download_dir),
            unzip=True
        )
        
        print("✅ TACO dataset downloaded from Kaggle!")
        return True
        
    except ImportError:
        print("❌ Kaggle API not installed. Run: pip install kaggle")
        setup_kaggle()
        return False
    except Exception as e:
        print(f"❌ Kaggle download failed: {e}")
        setup_kaggle()
        return False

def process_taco_annotations(annotations_path, images_dir):
    """Convert TACO COCO format to YOLO format."""
    print("🔧 Converting TACO annotations to YOLO format...")
    
    with open(annotations_path, 'r') as f:
        data = json.load(f)
    
    # TACO categories mapping to our 8 classes
    taco_to_yolo = {
        # Map TACO categories to our simplified classes
        'Aluminium foil': 7,          # general_litter
        'Battery': 7,                 # general_litter
        'Aluminium blister pack': 7,  # general_litter
        'Cans': 1,                    # can
        'Cigarette': 5,               # cigarette
        'Food Can': 1,                # can
        'Food waste': 6,              # food_wrapper
        'Glass bottle': 0,            # bottle
        'Glass jar': 0,               # bottle
        'Glass fragments': 7,         # general_litter
        'Metal bottle cap': 7,        # general_litter
        'Metal lid': 7,               # general_litter
        'Paper': 3,                   # paper
        'Paper bag': 3,               # paper
        'Plastic bottle': 0,          # bottle
        'Plastic bottle cap': 7,      # general_litter
        'Plastic lid': 7,             # general_litter
        'Plastic bag & wrapper': 2,   # plastic_bag
        'Plastic container': 7,       # general_litter
        'Plastic gloves': 2,          # plastic_bag
        'Plastic utensils': 7,        # general_litter
        'Pop tab': 7,                 # general_litter
        'Rope & strings': 7,          # general_litter
        'Six pack rings': 2,          # plastic_bag
        'Tupperware': 7,              # general_litter
        'Crisp packet': 6,            # food_wrapper
        'Food wrapper': 6,            # food_wrapper
        'Other plastic wrapper': 2,   # plastic_bag
        'Magazine paper': 3,          # paper
        'Tissues': 3,                 # paper
        'Wrapping paper': 3,          # paper
        'Normal paper': 3,            # paper
        'Paper cup': 3,               # paper
        'Drink carton': 4,            # cardboard
        'Disposable food container': 6,  # food_wrapper
        'Pizza box': 4,               # cardboard
        'Paper straw': 3,             # paper
        'Other carton': 4,            # cardboard
        'Toilet tube': 4,             # cardboard
        'Other plastic bottle': 0,    # bottle
        'Broken glass': 7,            # general_litter
        'Food Can': 1,                # can
        'Aerosol': 1,                 # can
        'Drink can': 1,               # can
        'Foam cup': 7,                # general_litter
        'Foam food container': 6,     # food_wrapper
        'Other plastic container': 7, # general_litter
        'Plastic film': 2,            # plastic_bag
        'Six pack rings': 2,          # plastic_bag
        'Garbage bag': 2,             # plastic_bag
        'Other plastic wrapper': 2,   # plastic_bag
        'Plastic shopping bag': 2,    # plastic_bag
        'Styrofoam piece': 7,         # general_litter
        'Rope': 7,                    # general_litter
        'Shoe': 7,                    # general_litter
        'Squeezable tube': 7,         # general_litter
        'Plastic bottle': 0,          # bottle
        'Disposable plastic cup': 7,  # general_litter
        'Other plastic': 7,           # general_litter
        'Cigarette butt': 5,          # cigarette
        'Glass bottle': 0,            # bottle
        'Glass cup': 0,               # bottle
        'Glass jar': 0,               # bottle
        'Unknown': 7,                 # general_litter
    }
    
    # Create category mapping
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    # Group annotations by image
    image_annotations = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in image_annotations:
            image_annotations[img_id] = []
        image_annotations[img_id].append(ann)
    
    # Create YOLO format directories
    for split in ['train', 'val', 'test']:
        (Path('data/processed_kaggle') / split / 'images').mkdir(parents=True, exist_ok=True)
        (Path('data/processed_kaggle') / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    processed_count = 0
    
    # Process each image
    for img_info in data['images']:
        img_id = img_info['id']
        img_name = img_info['file_name']
        
        # Check if image file exists
        img_path = images_dir / img_name
        if not img_path.exists():
            continue
        
        # Determine split (80% train, 10% val, 10% test)
        if processed_count % 10 < 8:
            split = 'train'
        elif processed_count % 10 == 8:
            split = 'val'
        else:
            split = 'test'
        
        # Copy image
        dest_img = Path('data/processed_kaggle') / split / 'images' / f'taco_{processed_count:05d}.jpg'
        shutil.copy2(img_path, dest_img)
        
        # Create YOLO annotations
        label_file = Path('data/processed_kaggle') / split / 'labels' / f'taco_{processed_count:05d}.txt'
        
        if img_id in image_annotations:
            with open(label_file, 'w') as f:
                for ann in image_annotations[img_id]:
                    category_name = categories[ann['category_id']]
                    
                    # Map to our YOLO class
                    if category_name in taco_to_yolo:
                        class_id = taco_to_yolo[category_name]
                    else:
                        class_id = 7  # general_litter
                    
                    # Convert COCO bbox to YOLO format
                    bbox = ann['bbox']  # [x, y, width, height]
                    img_w = img_info['width']
                    img_h = img_info['height']
                    
                    # YOLO format: center_x, center_y, width, height (normalized)
                    x_center = (bbox[0] + bbox[2] / 2) / img_w
                    y_center = (bbox[1] + bbox[3] / 2) / img_h
                    width = bbox[2] / img_w
                    height = bbox[3] / img_h
                    
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        else:
            # Create empty label file
            with open(label_file, 'w') as f:
                pass
        
        processed_count += 1
        
        if processed_count % 100 == 0:
            print(f"  Processed {processed_count} images...")
    
    print(f"✅ Processed {processed_count} images with real TACO annotations!")
    
    # Create dataset config
    config = {
        'path': str(Path('data/processed_kaggle').absolute()),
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
    
    with open('data/dataset_kaggle_taco.yaml', 'w') as f:
        import yaml
        yaml.dump(config, f, default_flow_style=False)
    
    print("✅ TACO dataset ready for training!")
    return True

def main():
    """Main function to download and prepare Kaggle TACO dataset."""
    print("🎯 Real TACO Dataset from Kaggle")
    print("=" * 35)
    print()
    print("This will download the OFFICIAL TACO dataset")
    print("for production-quality litter detection!")
    print()
    
    # Try to download from Kaggle
    if download_taco_kaggle():
        # Find annotations and images
        kaggle_dir = Path('data/raw/kaggle_taco')
        
        # Look for annotations file
        annotations_file = None
        images_dir = None
        
        for file_path in kaggle_dir.rglob('*.json'):
            if 'annotation' in file_path.name.lower():
                annotations_file = file_path
                break
        
        # Look for images directory
        for dir_path in kaggle_dir.rglob('*'):
            if dir_path.is_dir() and any(dir_path.glob('*.jpg')):
                images_dir = dir_path
                break
        
        if annotations_file and images_dir:
            print(f"📄 Found annotations: {annotations_file}")
            print(f"📁 Found images: {images_dir}")
            
            if process_taco_annotations(annotations_file, images_dir):
                print("\n🎉 Real TACO Dataset Ready!")
                print("🚀 Train with real data:")
                print("  python train_with_real_taco.py")
                print("\n💡 This is the REAL TACO dataset with:")
                print("  ✅ Thousands of real litter images")
                print("  ✅ Professional annotations")
                print("  ✅ Diverse environments")
                print("  ✅ Production-quality data")
        else:
            print("❌ Could not find annotations or images in downloaded data")
    else:
        print("\n💡 Manual download option:")
        print("1. Visit: https://www.kaggle.com/datasets/kneroma/tacotrashdataset/data")
        print("2. Download and extract to data/raw/kaggle_taco/")
        print("3. Run this script again")

if __name__ == "__main__":
    main()