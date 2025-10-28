#!/usr/bin/env python3
"""
Real-time littering detection using M4 Neural Engine.
Optimized for macOS with Core ML acceleration.
"""
import cv2
import numpy as np
import coremltools as ct
from pathlib import Path
import time
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Optional
import json

@dataclass
class Detection:
    """Detection result structure."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2

class LitterDetectorM4:
    """Real-time litter detection optimized for M4 Neural Engine."""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to Core ML model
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
        """Load the Core ML model."""
        try:
            print(f"🔧 Loading Core ML model from {self.model_path}")
            self.model = ct.models.MLModel(str(self.model_path))
            print("✓ Model loaded successfully")
            
            # Print model information
            spec = self.model.get_spec()
            print(f"📱 Model compute units: {spec.description.metadata.userDefined}")
            
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            print("💡 Make sure you've trained and exported the Core ML model first")
            raise
            
    def preprocess_image(self, image: np.ndarray, target_size: int = 416) -> np.ndarray:
        """
        Preprocess image for YOLO input.
        
        Args:
            image: Input image (BGR format)
            target_size: Target size for model input
            
        Returns:
            Preprocessed image array
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image while maintaining aspect ratio
        h, w = image_rgb.shape[:2]
        scale = target_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image_rgb, (new_w, new_h))
        
        # Create padded image
        padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        
        # Calculate padding offsets
        pad_x = (target_size - new_w) // 2
        pad_y = (target_size - new_h) // 2
        
        # Place resized image in center
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        
        # Normalize to [0, 1] and transpose to CHW format
        processed = padded.astype(np.float32) / 255.0
        processed = np.transpose(processed, (2, 0, 1))  # HWC to CHW
        processed = np.expand_dims(processed, axis=0)   # Add batch dimension
        
        return processed, scale, (pad_x, pad_y)
        
    def postprocess_detections(self, outputs: np.ndarray, original_shape: Tuple[int, int], 
                             scale: float, padding: Tuple[int, int]) -> List[Detection]:
        """
        Post-process model outputs to get final detections.
        
        Args:
            outputs: Raw model outputs
            original_shape: Original image shape (H, W)
            scale: Scaling factor used in preprocessing
            padding: Padding offsets (pad_x, pad_y)
            
        Returns:
            List of Detection objects
        """
        detections = []
        
        # Handle different output formats
        if isinstance(outputs, dict):
            # Extract the main output tensor
            output_key = list(outputs.keys())[0]
            outputs = outputs[output_key]
        
        # Outputs shape should be [1, num_detections, 85] for YOLO
        # Where 85 = 4 (bbox) + 1 (confidence) + 80 (classes)
        if len(outputs.shape) == 3:
            outputs = outputs[0]  # Remove batch dimension
            
        # Apply confidence threshold
        confidences = outputs[:, 4]  # Object confidence
        valid_indices = confidences > self.confidence_threshold
        
        if not np.any(valid_indices):
            return detections
            
        valid_outputs = outputs[valid_indices]
        
        # Extract bounding boxes and class predictions
        boxes = valid_outputs[:, :4]  # x_center, y_center, width, height
        obj_conf = valid_outputs[:, 4]
        class_probs = valid_outputs[:, 5:5+len(self.class_names)]
        
        # Get class predictions
        class_ids = np.argmax(class_probs, axis=1)
        class_confidences = np.max(class_probs, axis=1)
        final_confidences = obj_conf * class_confidences
        
        # Convert center format to corner format
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        
        # Scale back to original image coordinates
        pad_x, pad_y = padding
        original_h, original_w = original_shape
        
        x1 = (x1 * 416 - pad_x) / scale
        y1 = (y1 * 416 - pad_y) / scale
        x2 = (x2 * 416 - pad_x) / scale
        y2 = (y2 * 416 - pad_y) / scale
        
        # Clip to image boundaries
        x1 = np.clip(x1, 0, original_w)
        y1 = np.clip(y1, 0, original_h)
        x2 = np.clip(x2, 0, original_w)
        y2 = np.clip(y2, 0, original_h)
        
        # Create Detection objects
        for i in range(len(x1)):
            if final_confidences[i] > self.confidence_threshold:
                detection = Detection(
                    class_id=int(class_ids[i]),
                    class_name=self.class_names[class_ids[i]],
                    confidence=float(final_confidences[i]),
                    bbox=(int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]))
                )
                detections.append(detection)
        
        return detections
        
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
            
        # Preprocess image
        processed_image, scale, padding = self.preprocess_image(image)
        
        try:
            # Run inference on M4 Neural Engine
            start_time = time.time()
            
            # Core ML expects input as a dictionary
            input_dict = {"image": processed_image}
            outputs = self.model.predict(input_dict)
            
            inference_time = time.time() - start_time
            
            # Post-process outputs
            detections = self.postprocess_detections(
                outputs, image.shape[:2], scale, padding
            )
            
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
            
    def run_camera(self, camera_id: int = 0):
        """
        Run real-time detection on camera feed.
        
        Args:
            camera_id: Camera device ID
        """
        print(f"📹 Starting camera detection (Camera ID: {camera_id})")
        print("Press 'q' to quit, 's' to save screenshot")
        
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
                
                # Display frame
                cv2.imshow('Litter Detection - M4 Neural Engine', result_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"detection_screenshot_{screenshot_counter:03d}.jpg"
                    cv2.imwrite(screenshot_path, result_frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
                    screenshot_counter += 1
                    
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✓ Camera detection stopped")
            
    def process_video(self, video_path: str, output_path: str = None):
        """
        Process a video file and save results.
        
        Args:
            video_path: Input video path
            output_path: Output video path (optional)
        """
        print(f"🎬 Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Failed to open video: {video_path}")
            return
            
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Video info: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Run detection
                detections = self.detect(frame)
                
                # Draw results
                result_frame = self.draw_detections(frame, detections)
                
                # Add frame info
                info_text = f"Frame: {frame_count}/{total_frames} | Detections: {len(detections)}"
                cv2.putText(result_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Write frame if output specified
                if writer:
                    writer.write(result_frame)
                    
                # Display progress
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    elapsed = time.time() - start_time
                    eta = (elapsed / max(frame_count, 1)) * (total_frames - frame_count)
                    print(f"Progress: {progress:.1f}% | ETA: {eta:.1f}s")
                    
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\n🛑 Processing interrupted")
            
        finally:
            cap.release()
            if writer:
                writer.release()
                print(f"✓ Output saved: {output_path}")
            
            processing_time = time.time() - start_time
            avg_fps = frame_count / processing_time
            print(f"✓ Processed {frame_count} frames in {processing_time:.1f}s (avg {avg_fps:.1f} FPS)")

def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(description='Real-time Litter Detection with M4 Neural Engine')
    parser.add_argument('--model', type=str, default='models/litter_detector_m4.mlmodel',
                       help='Path to Core ML model')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detections')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device ID')
    parser.add_argument('--video', type=str, default=None,
                       help='Process video file instead of camera')
    parser.add_argument('--output', type=str, default=None,
                       help='Output video path (for video processing)')
    
    args = parser.parse_args()
    
    print("🎯 Litter Detection System - M4 Neural Engine")
    print("=" * 50)
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"❌ Model not found: {args.model}")
        print("💡 Please train and export the model first using train_yolo_nano.py")
        return
        
    # Initialize detector
    try:
        detector = LitterDetectorM4(args.model, args.confidence)
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        return
        
    # Run detection
    if args.video:
        # Process video file
        if not Path(args.video).exists():
            print(f"❌ Video file not found: {args.video}")
            return
            
        detector.process_video(args.video, args.output)
    else:
        # Run real-time camera detection
        detector.run_camera(args.camera)

if __name__ == "__main__":
    main()