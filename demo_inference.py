#!/usr/bin/env python3
"""
Demo inference script using PyTorch model (fallback for Core ML issues).
Demonstrates littering detection with the trained YOLOv8-nano model.
"""
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import time
import argparse
from dataclasses import dataclass
from typing import List, Tuple
import torch

@dataclass
class Detection:
    """Detection result structure."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2

class LitterDetectorDemo:
    """Demo litter detection using PyTorch YOLO model."""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to PyTorch model (.pt file)
            confidence_threshold: Minimum confidence for detections
        """
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = [
            'bottle', 'can', 'plastic_bag', 'paper', 
            'cardboard', 'cigarette', 'food_wrapper', 'general_litter'
        ]
        self.colors = self._generate_colors()
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        self.load_model()
        
    def _generate_colors(self) -> List[Tuple[int, int, int]]:
        """Generate distinct colors for each class."""
        np.random.seed(42)  # For consistent colors
        return [(np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255)) 
                for _ in range(len(self.class_names))]
        
    def load_model(self):
        """Load the PyTorch YOLO model."""
        try:
            print(f"🔧 Loading PyTorch model from {self.model_path}")
            
            # Set device - prefer MPS for Apple Silicon
            if torch.backends.mps.is_available():
                device = 'mps'
                print("📱 Using Apple Metal Performance Shaders (MPS)")
            else:
                device = 'cpu'
                print("🖥️  Using CPU")
            
            self.model = YOLO(str(self.model_path))
            self.model.to(device)
            
            print("✅ Model loaded successfully")
            print(f"🎯 Device: {device}")
            print(f"📊 Classes: {len(self.class_names)}")
            
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise
            
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on a single image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of detections
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
            
        try:
            # Run inference
            start_time = time.time()
            results = self.model(image, conf=self.confidence_threshold, verbose=False)
            inference_time = time.time() - start_time
            
            detections = []
            
            # Process results
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for i in range(len(boxes)):
                        if confidences[i] >= self.confidence_threshold:
                            x1, y1, x2, y2 = boxes[i].astype(int)
                            class_id = class_ids[i]
                            
                            # Ensure class_id is within valid range
                            if 0 <= class_id < len(self.class_names):
                                detection = Detection(
                                    class_id=class_id,
                                    class_name=self.class_names[class_id],
                                    confidence=float(confidences[i]),
                                    bbox=(x1, y1, x2, y2)
                                )
                                detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ Inference error: {e}")
            return []
            
    def draw_detections(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Draw detection results on image.
        
        Args:
            image: Input image
            detections: List of detections
            
        Returns:
            Image with drawn detections
        """
        result_image = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            color = self.colors[detection.class_id]
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            # Draw label background
            cv2.rectangle(result_image, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), 
                         color, -1)
            
            # Draw label text
            cv2.putText(result_image, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return result_image
        
    def update_fps(self):
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = current_time
            
    def test_with_sample_image(self):
        """Test detection with a sample synthetic image."""
        print("🧪 Testing with synthetic sample image...")
        
        # Create a synthetic test image
        from PIL import Image, ImageDraw
        import random
        
        # Create a test image with colored rectangles (simulating litter)
        img = Image.new('RGB', (640, 480), color='lightgray')
        draw = ImageDraw.Draw(img)
        
        # Add some colored rectangles (simulating litter items)
        for _ in range(5):
            x1, y1 = random.randint(50, 500), random.randint(50, 350)
            x2, y2 = x1 + random.randint(30, 100), y1 + random.randint(30, 80)
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            draw.rectangle([x1, y1, x2, y2], fill=color)
        
        # Convert PIL to OpenCV format
        test_image = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        
        # Run detection
        print("🔍 Running detection...")
        start_time = time.time()
        detections = self.detect(test_image)
        inference_time = time.time() - start_time
        
        print(f"⚡ Inference time: {inference_time*1000:.1f}ms")
        print(f"🎯 Found {len(detections)} detections")
        
        # Draw results
        result_image = self.draw_detections(test_image, detections)
        
        # Save test result
        output_path = "test_detection_result.jpg"
        cv2.imwrite(output_path, result_image)
        print(f"💾 Test result saved: {output_path}")
        
        # Print detection details
        for i, detection in enumerate(detections):
            print(f"  Detection {i+1}: {detection.class_name} ({detection.confidence:.2f})")
        
        return len(detections) > 0
        
    def run_camera(self, camera_id: int = 0):
        """
        Run real-time detection on camera feed.
        
        Args:
            camera_id: Camera device ID
        """
        print(f"📹 Starting camera detection (Camera ID: {camera_id})")
        print("Press 'q' to quit, 's' to save screenshot, 't' to run test")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ Failed to open camera {camera_id}")
            return
            
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        screenshot_counter = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read frame")
                    break
                    
                # Run detection
                detections = self.detect(frame)
                
                # Draw results
                result_frame = self.draw_detections(frame, detections)
                
                # Update FPS
                self.update_fps()
                
                # Draw FPS and detection count
                info_text = f"FPS: {self.current_fps} | Detections: {len(detections)}"
                cv2.putText(result_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Draw instructions
                instructions = "Press: 'q'=quit, 's'=screenshot, 't'=test"
                cv2.putText(result_frame, instructions, (10, result_frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('Litter Detection Demo - PyTorch', result_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"detection_screenshot_{screenshot_counter:03d}.jpg"
                    cv2.imwrite(screenshot_path, result_frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
                    screenshot_counter += 1
                elif key == ord('t'):
                    print("🧪 Running test detection...")
                    self.test_with_sample_image()
                    
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✓ Camera detection stopped")

def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(description='Demo Litter Detection with PyTorch')
    parser.add_argument('--model', type=str, default='runs/detect/train/weights/best.pt',
                       help='Path to PyTorch model')
    parser.add_argument('--confidence', type=float, default=0.3,
                       help='Confidence threshold for detections')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device ID')
    parser.add_argument('--test', action='store_true',
                       help='Run test with synthetic image only')
    
    args = parser.parse_args()
    
    print("🎯 Litter Detection Demo - PyTorch Model")
    print("=" * 45)
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"❌ Model not found: {args.model}")
        print("💡 Please train the model first using: python train_yolo_nano.py")
        return
        
    # Initialize detector
    try:
        detector = LitterDetectorDemo(args.model, args.confidence)
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        return
        
    if args.test:
        # Run test only
        success = detector.test_with_sample_image()
        if success:
            print("✅ Test completed successfully!")
        else:
            print("⚠️  No detections found in test image")
    else:
        # Run camera detection with test option
        detector.run_camera(args.camera)

if __name__ == "__main__":
    main()