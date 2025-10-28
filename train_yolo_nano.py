#!/usr/bin/env python3
"""
YOLOv8-nano training script optimized for M4 Neural Engine.
Trains a lightweight model for littering detection.
"""
import torch
import torch.nn as nn
from ultralytics import YOLO
from pathlib import Path
import yaml
import coremltools as ct
import os
import shutil

class LitterDetectionTrainer:
    def __init__(self, model_size='n', device='mps'):
        """
        Initialize trainer for littering detection.
        
        Args:
            model_size: YOLO model size ('n' for nano, 's' for small)
            device: Device to use ('mps' for M4, 'cpu', 'cuda')
        """
        self.model_size = model_size
        self.device = device
        self.model = None
        self.setup_paths()
        
    def setup_paths(self):
        """Setup directory paths."""
        self.data_dir = Path('data')
        self.models_dir = Path('models')
        self.results_dir = Path('results')
        
        # Create directories
        self.models_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        
    def create_sample_dataset(self):
        """Create a minimal dataset for demonstration."""
        print("📦 Creating sample dataset structure...")
        
        # Create YOLO format directories
        for split in ['train', 'val', 'test']:
            (self.data_dir / 'processed' / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.data_dir / 'processed' / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Create sample annotations (empty for now)
        sample_annotation = "0 0.5 0.5 0.2 0.3\n"  # class x_center y_center width height
        
        for split in ['train', 'val']:
            for i in range(3):
                label_file = self.data_dir / 'processed' / split / 'labels' / f'sample_{i}.txt'
                with open(label_file, 'w') as f:
                    f.write(sample_annotation)
        
        print("✓ Sample dataset structure created")
        
    def load_model(self):
        """Load YOLOv8-nano model."""
        print(f"🔧 Loading YOLOv8-{self.model_size} model...")
        
        model_name = f'yolov8{self.model_size}.pt'
        self.model = YOLO(model_name)
        
        print(f"✓ Model loaded: {model_name}")
        return self.model
        
    def configure_training(self):
        """Configure training parameters for M4 optimization."""
        return {
            'epochs': 50,          # Reduced for quick training
            'batch': 16,           # Small batch for M4
            'imgsz': 416,          # Smaller image size for speed
            'device': self.device,
            'workers': 4,          # Optimize for M4 cores
            'patience': 10,        # Early stopping
            'save_period': 10,     # Save checkpoints
            'cache': True,         # Cache images in RAM
            'amp': True,          # Mixed precision training
            'optimizer': 'AdamW',  # Efficient optimizer
            'lr0': 0.001,         # Learning rate
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'box': 7.5,           # Box loss gain
            'cls': 0.5,           # Class loss gain
            'dfl': 1.5,           # DFL loss gain
            'pose': 12.0,         # Pose loss gain
            'kobj': 1.0,          # Keypoint object loss gain
            'label_smoothing': 0.0,
            'nbs': 64,            # Nominal batch size
            'hsv_h': 0.015,       # Image HSV-Hue augmentation
            'hsv_s': 0.7,         # Image HSV-Saturation augmentation
            'hsv_v': 0.4,         # Image HSV-Value augmentation
            'degrees': 0.0,       # Image rotation
            'translate': 0.1,     # Image translation
            'scale': 0.5,         # Image scale
            'shear': 0.0,         # Image shear
            'perspective': 0.0,   # Image perspective
            'flipud': 0.0,        # Image flip up-down
            'fliplr': 0.5,        # Image flip left-right
            'mosaic': 1.0,        # Image mosaic
            'mixup': 0.0,         # Image mixup
            'copy_paste': 0.0,    # Segment copy-paste
        }
        
    def train(self, data_yaml_path):
        """Train the model."""
        print("🚀 Starting training...")
        
        if not self.model:
            self.load_model()
            
        # Get training configuration
        train_config = self.configure_training()
        
        # Start training
        results = self.model.train(
            data=data_yaml_path,
            **train_config
        )
        
        print("✓ Training completed!")
        return results
        
    def export_to_coreml(self, model_path=None):
        """Export trained model to Core ML format for M4 Neural Engine."""
        print("📱 Exporting to Core ML format...")
        
        if model_path is None:
            # Use the best model from training
            model_path = self.models_dir / 'best.pt'
            
        if not model_path.exists():
            print(f"❌ Model not found at {model_path}")
            return None
            
        # Load the trained model
        model = YOLO(model_path)
        
        # Export to Core ML
        coreml_path = self.models_dir / 'litter_detector_m4.mlmodel'
        
        try:
            # Export with optimizations for Neural Engine
            model.export(
                format='coreml',
                imgsz=416,
                optimize=True,
                simplify=True,
                int8=True,  # 8-bit quantization for Neural Engine
                nms=True,   # Include NMS in model
            )
            
            # Move the exported model to our models directory
            exported_files = list(Path('.').glob('*.mlmodel'))
            if exported_files:
                shutil.move(exported_files[0], coreml_path)
                print(f"✓ Core ML model saved: {coreml_path}")
                return coreml_path
            else:
                print("❌ Core ML export failed")
                return None
                
        except Exception as e:
            print(f"❌ Core ML export error: {e}")
            return None
            
    def create_demo_dataset(self):
        """Create a minimal demo dataset for testing."""
        print("🎯 Creating demo dataset...")
        
        # Import required modules
        import numpy as np
        from PIL import Image, ImageDraw
        import random
        
        # Create synthetic images with simple shapes representing litter
        def create_synthetic_image(width=416, height=416):
            # Create blank image
            img = Image.new('RGB', (width, height), color='lightgray')
            draw = ImageDraw.Draw(img)
            
            # Add random background elements
            for _ in range(random.randint(2, 5)):
                x1, y1 = random.randint(0, width//2), random.randint(0, height//2)
                x2, y2 = x1 + random.randint(20, 60), y1 + random.randint(20, 60)
                color = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
                draw.rectangle([x1, y1, x2, y2], fill=color)
            
            return img
        
        # Create demo images and labels
        splits = {'train': 20, 'val': 5, 'test': 5}
        
        for split, count in splits.items():
            images_dir = self.data_dir / 'processed' / split / 'images'
            labels_dir = self.data_dir / 'processed' / split / 'labels'
            
            # Create directories if they don't exist
            images_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            
            for i in range(count):
                # Create synthetic image
                img = create_synthetic_image()
                img_path = images_dir / f'demo_{i:03d}.jpg'
                img.save(img_path)
                
                # Create corresponding label
                label_path = labels_dir / f'demo_{i:03d}.txt'
                with open(label_path, 'w') as f:
                    # Add 1-2 random bounding boxes
                    for _ in range(random.randint(1, 2)):
                        class_id = random.randint(0, 7)  # Random class from 0-7
                        x_center = random.uniform(0.2, 0.8)
                        y_center = random.uniform(0.2, 0.8)
                        width = random.uniform(0.1, 0.3)
                        height = random.uniform(0.1, 0.3)
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print("✓ Demo dataset created with synthetic images")

def main():
    """Main training function."""
    print("🎯 Starting Littering Detection Training for M4 Neural Engine")
    print("=" * 60)
    
    # Initialize trainer
    trainer = LitterDetectionTrainer(model_size='n', device='mps')
    
    # Create demo dataset
    trainer.create_demo_dataset()
    
    # Check if dataset config exists
    dataset_yaml = Path('data/dataset.yaml')
    if not dataset_yaml.exists():
        print("❌ Dataset configuration not found. Creating default...")
        # Create default dataset config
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
        
        with open(dataset_yaml, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    
    # Load and train model
    trainer.load_model()
    
    # Train the model
    results = trainer.train(str(dataset_yaml))
    
    # Export to Core ML
    coreml_model = trainer.export_to_coreml()
    
    print("\n🎉 Training Pipeline Complete!")
    print(f"📊 Results saved in: {trainer.results_dir}")
    print(f"🤖 Models saved in: {trainer.models_dir}")
    if coreml_model:
        print(f"📱 Core ML model ready for M4: {coreml_model}")
    
    print("\nNext steps:")
    print("1. Test the Core ML model on M4 hardware")
    print("2. Implement real-time inference application")
    print("3. Optimize for production deployment")

if __name__ == "__main__":
    main()