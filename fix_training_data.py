#!/usr/bin/env python3
"""
Fix the training data issue - create better diverse dataset.
"""
import cv2
import numpy as np
from pathlib import Path
import random
import json
from PIL import Image, ImageDraw

def create_better_synthetic_dataset():
    """Create a much better synthetic dataset with proper class balance."""
    print("🔧 Creating improved synthetic dataset...")
    
    # Create directories
    for split in ['train', 'val', 'test']:
        (Path('data/fixed') / split / 'images').mkdir(parents=True, exist_ok=True)
        (Path('data/fixed') / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Class information with distinct visual characteristics
    classes = {
        0: {'name': 'bottle', 'color_ranges': [(0, 100, 200), (50, 150, 255)], 'shape': 'tall_rect'},
        1: {'name': 'can', 'color_ranges': [(150, 150, 150), (200, 200, 200)], 'shape': 'short_rect'},
        2: {'name': 'plastic_bag', 'color_ranges': [(200, 200, 200), (255, 255, 255)], 'shape': 'irregular'},
        3: {'name': 'paper', 'color_ranges': [(240, 240, 240), (255, 255, 255)], 'shape': 'square'},
        4: {'name': 'cardboard', 'color_ranges': [(139, 119, 101), (160, 140, 120)], 'shape': 'large_rect'},
        5: {'name': 'cigarette', 'color_ranges': [(255, 255, 255), (200, 150, 100)], 'shape': 'thin_line'},
        6: {'name': 'food_wrapper', 'color_ranges': [(255, 200, 0), (255, 100, 100)], 'shape': 'small_rect'},
        7: {'name': 'general_litter', 'color_ranges': [(100, 100, 100), (150, 150, 150)], 'shape': 'circle'}
    }
    
    def draw_object(img, class_id, x, y, w, h):
        """Draw a specific object type with distinct characteristics."""
        class_info = classes[class_id]
        color = random.choice(class_info['color_ranges'])
        shape = class_info['shape']
        
        if shape == 'tall_rect':  # bottle
            cv2.rectangle(img, (x, y), (x + w//3, y + h), color, -1)
            cv2.circle(img, (x + w//6, y), w//6, color, -1)
        elif shape == 'short_rect':  # can
            cv2.rectangle(img, (x, y), (x + w, y + h//2), color, -1)
            cv2.rectangle(img, (x, y), (x + w, y + h//2), (0, 0, 0), 2)
        elif shape == 'irregular':  # plastic bag
            points = np.array([[x, y], [x+w, y+h//3], [x+w//2, y+h], [x, y+h//2]], np.int32)
            cv2.fillPoly(img, [points], color)
        elif shape == 'square':  # paper
            cv2.rectangle(img, (x, y), (x + w, y + w), color, -1)
        elif shape == 'large_rect':  # cardboard
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
            # Add corrugation lines
            for i in range(3):
                line_y = y + (i + 1) * h // 4
                cv2.line(img, (x, line_y), (x + w, line_y), (0, 0, 0), 1)
        elif shape == 'thin_line':  # cigarette
            cv2.rectangle(img, (x, y), (x + w//5, y + h), color, -1)
            cv2.circle(img, (x + w//10, y), w//10, (255, 100, 0), -1)  # Orange tip
        elif shape == 'small_rect':  # food wrapper
            cv2.rectangle(img, (x, y), (x + w, y + h//3), color, -1)
            # Add crinkled effect
            for _ in range(5):
                px, py = x + random.randint(0, w), y + random.randint(0, h//3)
                cv2.circle(img, (px, py), 2, (255, 255, 255), -1)
        else:  # circle for general litter
            cv2.circle(img, (x + w//2, y + h//2), min(w, h)//2, color, -1)
    
    # Generate balanced dataset
    images_per_split = {'train': 200, 'val': 50, 'test': 50}
    
    for split, num_images in images_per_split.items():
        print(f"  📊 Creating {num_images} images for {split}...")
        
        for i in range(num_images):
            # Create background
            img = np.random.randint(50, 150, (416, 416, 3), dtype=np.uint8)
            
            # Add noise/texture for realism
            noise = np.random.normal(0, 20, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Generate 1-4 objects per image
            num_objects = random.randint(1, 4)
            annotations = []
            
            for _ in range(num_objects):
                # Ensure class balance - force different classes
                if len(annotations) == 0:
                    class_id = random.randint(0, 7)
                else:
                    # Try to avoid repeating classes in same image
                    existing_classes = [ann[0] for ann in annotations]
                    available_classes = [c for c in range(8) if c not in existing_classes]
                    if available_classes:
                        class_id = random.choice(available_classes)
                    else:
                        class_id = random.randint(0, 7)
                
                # Random position and size
                max_size = 80
                min_size = 20
                w = random.randint(min_size, max_size)
                h = random.randint(min_size, max_size)
                x = random.randint(10, 416 - w - 10)
                y = random.randint(10, 416 - h - 10)
                
                # Draw object
                draw_object(img, class_id, x, y, w, h)
                
                # Convert to YOLO format
                x_center = (x + w/2) / 416
                y_center = (y + h/2) / 416
                width = w / 416
                height = h / 416
                
                annotations.append([class_id, x_center, y_center, width, height])
            
            # Save image
            img_name = f"litter_{split}_{i:04d}.jpg"
            img_path = Path('data/fixed') / split / 'images' / img_name
            cv2.imwrite(str(img_path), img)
            
            # Save annotations
            label_name = f"litter_{split}_{i:04d}.txt"
            label_path = Path('data/fixed') / split / 'labels' / label_name
            
            with open(label_path, 'w') as f:
                for ann in annotations:
                    f.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")
        
        print(f"    ✅ Created {num_images} images for {split}")
    
    # Create dataset config
    config = {
        'path': str(Path('data/fixed').absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'names': {i: classes[i]['name'] for i in range(8)}
    }
    
    with open('data/dataset_fixed.yaml', 'w') as f:
        import yaml
        yaml.dump(config, f, default_flow_style=False)
    
    print("✅ Fixed dataset created!")
    print(f"📊 Total images: {sum(images_per_split.values())}")
    print("🎯 Classes balanced with distinct visual features")
    
    return True

def main():
    """Create better dataset and retrain."""
    print("🚨 Fixing 'Everything is a Can' Problem")
    print("=" * 45)
    print()
    print("The issue: Too few training images (only 3) caused overfitting")
    print("The fix: Create 300 balanced synthetic images with distinct visual features")
    print()
    
    success = create_better_synthetic_dataset()
    
    if success:
        print("\n✅ Dataset fixed!")
        print("🚀 Next steps:")
        print("1. Train with new dataset: python train_yolo_nano.py")
        print("2. Update dataset config to use: data/dataset_fixed.yaml")
        print("3. Test with camera again")
        
        print("\n💡 Improvements made:")
        print("  ✅ 300 total images (vs 3 before)")
        print("  ✅ Balanced classes (no more 'can bias')")
        print("  ✅ Distinct visual features per class")
        print("  ✅ Proper train/val/test splits")

if __name__ == "__main__":
    main()