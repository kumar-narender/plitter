#!/usr/bin/env python3
"""
Export trained YOLOv8 model to Core ML format for M4 Neural Engine.
"""
from ultralytics import YOLO
from pathlib import Path
import shutil

def export_model_to_coreml():
    """Export the best trained model to Core ML format."""
    print("🔧 Exporting trained model to Core ML...")
    
    # Load the best trained model
    model_path = Path("runs/detect/train/weights/best.pt")
    
    if not model_path.exists():
        print(f"❌ Trained model not found at {model_path}")
        return None
    
    print(f"📂 Loading model from {model_path}")
    model = YOLO(str(model_path))
    
    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    try:
        print("🚀 Starting Core ML export...")
        print("⚠️  This may take a few minutes...")
        
        # Export to Core ML with Neural Engine optimizations
        success = model.export(
            format='coreml',
            imgsz=416,
            optimize=True,     # Optimize for inference
            simplify=True,     # Simplify model
            int8=True,        # INT8 quantization for Neural Engine
            nms=True,         # Include NMS in model
            half=False,       # Don't use FP16 (use INT8 instead)
        )
        
        print("✅ Core ML export completed!")
        
        # Find and move the exported model
        exported_files = list(Path('.').glob('best*.mlmodel'))
        if exported_files:
            source_path = exported_files[0]
            dest_path = models_dir / 'litter_detector_m4.mlmodel'
            
            print(f"📦 Moving {source_path} to {dest_path}")
            shutil.move(str(source_path), str(dest_path))
            
            print(f"✅ Core ML model ready: {dest_path}")
            print(f"📊 Model size: {dest_path.stat().st_size / (1024*1024):.1f} MB")
            
            return dest_path
        else:
            print("❌ No Core ML model found after export")
            return None
            
    except Exception as e:
        print(f"❌ Export failed: {e}")
        return None

def main():
    """Main export function."""
    print("🎯 YOLOv8 to Core ML Export for M4 Neural Engine")
    print("=" * 50)
    
    model_path = export_model_to_coreml()
    
    if model_path:
        print("\n🎉 Export successful!")
        print(f"📱 Core ML model: {model_path}")
        print("\nNext steps:")
        print("1. Test real-time inference: python realtime_inference.py")
        print("2. Run with camera: python realtime_inference.py --camera 0")
        print("3. Process video: python realtime_inference.py --video input.mp4")
        
        print("\n🔍 Model info:")
        print(f"  - Format: Core ML (.mlmodel)")
        print(f"  - Optimization: INT8 quantization for Neural Engine")
        print(f"  - Input size: 416x416 pixels")
        print(f"  - Classes: 8 litter types")
        print(f"  - Target device: M4 Neural Engine")
    else:
        print("\n❌ Export failed!")
        print("Please check the error messages above.")

if __name__ == "__main__":
    main()