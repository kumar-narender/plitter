#!/usr/bin/env python3
"""
Quick training with pLitter dataset for camera testing.
"""
from ultralytics import YOLO
from pathlib import Path

def train_plitter_quick():
    """Quick training with pLitter dataset."""
    print("🎯 Quick Training with pLitter Dataset")
    print("=" * 45)
    
    # Check dataset
    dataset_config = Path('data/dataset_plitter.yaml')
    if not dataset_config.exists():
        print("❌ pLitter dataset not found")
        return None
    
    print("📊 Using real pLitter dataset from GitHub")
    
    # Load model
    model = YOLO('yolov8n.pt')
    
    # Quick training for camera testing
    results = model.train(
        data=str(dataset_config),
        epochs=20,           # Quick training
        batch=8,            # Small batch
        imgsz=416,          # M4 optimized
        device='mps',       # Apple Metal
        workers=4,
        patience=5,
        cache=True,
        amp=True,
        project='runs/detect',
        name='plitter_quick'
    )
    
    best_model = Path('runs/detect/plitter_quick/weights/best.pt')
    
    if best_model.exists():
        print(f"🏆 pLitter model ready: {best_model}")
        return str(best_model)
    
    return None

if __name__ == "__main__":
    model_path = train_plitter_quick()
    
    if model_path:
        print("\n🎉 pLitter Model Ready!")
        print("🚀 Test with your camera:")
        print(f"  python demo_inference.py --model {model_path} --confidence 0.3")
    else:
        print("❌ Training failed")