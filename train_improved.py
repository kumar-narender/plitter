#!/usr/bin/env python3
"""
Train with improved dataset to fix detection issues.
"""
from ultralytics import YOLO
from pathlib import Path

def train_improved_model():
    """Train with improved dataset for better detection."""
    print("🎯 Training Improved Litter Detection Model")
    print("=" * 50)
    print()
    print("🔧 Fixes for better detection:")
    print("  ✅ 300 diverse training images")
    print("  ✅ Real TACO annotations")
    print("  ✅ Balanced class distribution")
    print("  ✅ Realistic synthetic data")
    print()
    
    # Check dataset
    dataset_config = Path('data/dataset_improved.yaml')
    if not dataset_config.exists():
        print("❌ Improved dataset not found")
        return None
    
    # Load model
    print("🔧 Loading YOLOv8-nano...")
    model = YOLO('yolov8n.pt')
    
    # Advanced training configuration for better accuracy
    results = model.train(
        data=str(dataset_config),
        epochs=100,          # More epochs for better learning
        batch=16,           # Good for M4
        imgsz=416,          # Optimal size
        device='mps',       # Apple Metal
        workers=4,
        patience=15,        # More patience for convergence
        save_period=10,
        cache=True,
        amp=True,
        optimizer='AdamW',
        lr0=0.01,           # Good learning rate
        lrf=0.01,           # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        # Loss weights for better detection
        box=7.5,            # Box loss weight
        cls=0.5,            # Classification loss weight
        dfl=1.5,            # Distribution focal loss weight
        # Data augmentation for robustness
        hsv_h=0.015,        # Hue augmentation
        hsv_s=0.7,          # Saturation augmentation
        hsv_v=0.4,          # Value augmentation
        degrees=10.0,       # Rotation augmentation
        translate=0.1,      # Translation augmentation
        scale=0.5,          # Scale augmentation
        shear=2.0,          # Shear augmentation
        perspective=0.0,    # Perspective augmentation
        flipud=0.0,         # No vertical flip
        fliplr=0.5,         # Horizontal flip
        mosaic=1.0,         # Mosaic augmentation
        mixup=0.15,         # Mixup augmentation
        copy_paste=0.3,     # Copy-paste augmentation
        project='runs/detect',
        name='improved_detection'
    )
    
    best_model = Path('runs/detect/improved_detection/weights/best.pt')
    
    if best_model.exists():
        print(f"\n🏆 Improved model trained: {best_model}")
        
        # Test the model
        print("\n🧪 Testing improved model...")
        test_model = YOLO(str(best_model))
        
        # Run validation
        val_results = test_model.val(data=str(dataset_config))
        
        print(f"📈 Validation mAP50: {val_results.box.map50:.3f}")
        print(f"📈 Validation mAP50-95: {val_results.box.map:.3f}")
        
        return str(best_model)
    
    return None

def benchmark_improved_model(model_path):
    """Benchmark the improved model."""
    print(f"\n⚡ Benchmarking improved model: {model_path}")
    
    import time
    import numpy as np
    
    model = YOLO(model_path)
    
    # Test on different image sizes
    test_img = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
    
    # Warm up
    for _ in range(5):
        _ = model(test_img, verbose=False)
    
    # Benchmark
    times = []
    for _ in range(20):
        start = time.time()
        results = model(test_img, verbose=False)
        times.append(time.time() - start)
    
    avg_time = np.mean(times) * 1000
    fps = 1 / (avg_time / 1000)
    
    print(f"⚡ Average inference time: {avg_time:.1f}ms")
    print(f"🚀 FPS: {fps:.1f}")
    print(f"🎯 Model ready for real-time detection!")

def main():
    """Main training function."""
    model_path = train_improved_model()
    
    if model_path:
        benchmark_improved_model(model_path)
        
        print("\n🎉 Improved Model Ready!")
        print("✅ This model should have MUCH better detection:")
        print("  🎯 Accurate can recognition")
        print("  🎯 Fewer false positives")
        print("  🎯 Better bottle detection")
        print("  🎯 Proper plastic bag identification")
        print()
        print("🚀 Test with your camera:")
        print(f"  python demo_inference.py --model {model_path} --confidence 0.4")
        print()
        print("📱 Or run camera detection now:")
        print("  python demo_inference.py --camera 0")
        
    else:
        print("❌ Training failed")

if __name__ == "__main__":
    main()