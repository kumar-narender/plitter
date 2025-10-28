#!/usr/bin/env python3
"""
Test camera access and find available cameras.
"""
import cv2
import time

def test_camera_access():
    """Test different camera IDs to find working camera."""
    print("🔍 Testing camera access...")
    
    # Test multiple camera IDs
    for camera_id in range(3):
        print(f"\n📹 Testing camera ID: {camera_id}")
        
        try:
            cap = cv2.VideoCapture(camera_id)
            
            if cap.isOpened():
                # Try to read a frame
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    height, width = frame.shape[:2]
                    print(f"✅ Camera {camera_id} working: {width}x{height}")
                    
                    # Display for 3 seconds
                    print("📺 Showing preview for 3 seconds...")
                    start_time = time.time()
                    
                    while time.time() - start_time < 3:
                        ret, frame = cap.read()
                        if ret:
                            cv2.imshow(f'Camera {camera_id} Test', frame)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break
                    
                    cv2.destroyAllWindows()
                    cap.release()
                    return camera_id
                else:
                    print(f"❌ Camera {camera_id} opened but no frame")
            else:
                print(f"❌ Cannot open camera {camera_id}")
                
            cap.release()
            
        except Exception as e:
            print(f"❌ Error with camera {camera_id}: {e}")
    
    print("\n❌ No working cameras found")
    print("\n💡 Solutions:")
    print("1. Check camera permissions in System Preferences > Security & Privacy > Camera")
    print("2. Close other apps using the camera")
    print("3. Try external USB camera")
    print("4. Run: tccutil reset Camera")
    
    return None

if __name__ == "__main__":
    working_camera = test_camera_access()
    if working_camera is not None:
        print(f"\n🎉 Use camera ID {working_camera} for detection!")
        print(f"Run: python demo_inference.py --camera {working_camera}")
    else:
        print("\n📷 Alternative: Use video file testing")
        print("Run: python demo_inference.py --test")