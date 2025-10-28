#!/usr/bin/env python3
"""
Train with the fixed, balanced dataset to solve the 'everything is a can' problem.
"""
from ultralytics import YOLO
from pathlib import Path

def train_with_fixed_data():
    """Train with the fixed dataset."""
    print("🎯 Training with Fixed Balanced Dataset")
    print("=" * 45)
    
    # Check if fixed dataset exists
    dataset_config = Path('data/dataset_fixed.yaml')
    if not dataset_config.exists():
        print("❌ Fixed dataset not found. Please run fix_training_data.py first")
        return
    
    print("📊 Using balanced dataset with 300 images")
    print("🎯 Classes: 8 litter types with distinct visual features")
    
    # Load model
    print("🔧 Loading YOLOv8-nano...")
    model = YOLO('yolov8n.pt')
    
    # Train with fixed data
    results = model.train(
        data=str(dataset_config),
        epochs=30,           # Fewer epochs for faster training
        batch=16,           # Good batch size for M4
        imgsz=416,          # Optimal for M4
        device='mps',       # Apple Metal
        workers=4,
        patience=10,
        save_period=10,
        cache=True,
        amp=True,
        optimizer='AdamW',
        lr0=0.01,           # Good learning rate
        project='runs/detect',
        name='fixed_balanced'
    )
    
    print("✅ Training with balanced data complete!")
    best_model = Path('runs/detect/fixed_balanced/weights/best.pt')
    
    if best_model.exists():
        print(f"🏆 Best model: {best_model}")
        return str(best_model)
    
    return None

if __name__ == "__main__":
    model_path = train_with_fixed_data()
    
    if model_path:
        print("\n🎉 Fixed Model Ready!")
        print("🚀 Test it now:")
        print(f"  python demo_inference.py --model {model_path} --confidence 0.3")
        print("\n💡 This model should now correctly identify different litter types!")
        print("  No more 'everything is a can' problem! 🎯")
    else:
        print("❌ Training failed")