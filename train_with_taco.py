#!/usr/bin/env python3
"""
Train YOLOv8-nano with TACO dataset for real littering detection.
"""
import torch
from ultralytics import YOLO
from pathlib import Path
import yaml

def train_with_taco():
    """Train model with TACO dataset."""
    print("🎯 Training with TACO Dataset for Real Litter Detection")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_config = Path('data/dataset_real.yaml')
    if not dataset_config.exists():
        print("❌ Real dataset not found. Please run download_real_datasets.py first")
        return
    
    # Load dataset config
    with open(dataset_config, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"📊 Dataset: {config['path']}")
    print(f"🎯 Classes: {len(config['names'])}")
    for idx, name in config['names'].items():
        print(f"  {idx}: {name}")
    
    # Initialize model
    print("\n🔧 Loading YOLOv8-nano...")
    model = YOLO('yolov8n.pt')  # Start with pretrained weights
    
    # Configure training for M4 optimization
    train_config = {
        'data': str(dataset_config),
        'epochs': 100,         # More epochs for real data
        'batch': 8,           # Smaller batch for limited data
        'imgsz': 416,         # Optimal size for M4
        'device': 'mps',      # Apple Metal Performance Shaders
        'workers': 4,         # Optimize for M4 cores
        'patience': 15,       # Early stopping patience
        'save_period': 10,    # Save checkpoints
        'cache': True,        # Cache images
        'amp': True,          # Mixed precision
        'optimizer': 'AdamW', # Efficient optimizer
        'lr0': 0.01,          # Higher learning rate for real data
        'lrf': 0.01,          # Final learning rate
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'box': 7.5,           # Box loss gain
        'cls': 0.5,           # Class loss gain
        'dfl': 1.5,           # DFL loss gain
        'hsv_h': 0.015,       # Data augmentation
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 10.0,      # Rotation augmentation
        'translate': 0.1,     # Translation augmentation
        'scale': 0.5,         # Scale augmentation
        'shear': 2.0,         # Shear augmentation
        'perspective': 0.0,   # Perspective augmentation
        'flipud': 0.0,        # Vertical flip
        'fliplr': 0.5,        # Horizontal flip
        'mosaic': 1.0,        # Mosaic augmentation
        'mixup': 0.15,        # Mixup augmentation
        'copy_paste': 0.3,    # Copy-paste augmentation
        'project': 'runs/detect',
        'name': 'taco_litter_detection'
    }
    
    print("\n🚀 Starting training with TACO dataset...")
    print("⚙️  Training configuration:")
    print(f"  📏 Image size: {train_config['imgsz']}")
    print(f"  🔄 Epochs: {train_config['epochs']}")
    print(f"  📦 Batch size: {train_config['batch']}")
    print(f"  🎯 Device: {train_config['device']}")
    print(f"  📚 Learning rate: {train_config['lr0']}")
    
    # Start training
    try:
        results = model.train(**train_config)
        
        print("\n✅ Training completed successfully!")
        print(f"📊 Results saved in: runs/detect/taco_litter_detection/")
        
        # Get best model path
        best_model = Path('runs/detect/taco_litter_detection/weights/best.pt')
        
        if best_model.exists():
            print(f"🏆 Best model: {best_model}")
            
            # Test the model
            print("\n🧪 Testing trained model...")
            test_model = YOLO(str(best_model))
            
            # Run validation
            val_results = test_model.val(data=str(dataset_config))
            
            print(f"📈 Validation mAP50: {val_results.box.map50:.3f}")
            print(f"📈 Validation mAP50-95: {val_results.box.map:.3f}")
            
            return str(best_model)
        else:
            print("❌ Best model not found")
            return None
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None

def main():
    """Main training function."""
    best_model = train_with_taco()
    
    if best_model:
        print("\n🎉 TACO Training Complete!")
        print("🚀 Next steps:")
        print(f"1. Test model: python demo_inference.py --model {best_model}")
        print("2. Run camera detection with new model")
        print("3. The model is now trained on real litter data!")
        
        print("\n💡 Model improvements with TACO dataset:")
        print("  ✅ Real-world litter images")
        print("  ✅ Diverse environmental conditions")
        print("  ✅ Accurate object annotations")
        print("  ✅ Better generalization")
    else:
        print("\n❌ Training failed. Check logs above.")

if __name__ == "__main__":
    main()