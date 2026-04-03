"""
Example usage of the Face Verification System

This script demonstrates how to use the FaceVerificationSystem class
with real images and different threshold values.
"""

import cv2
import numpy as np
from face_verification import FaceVerificationSystem
import os


def example_1_basic_usage():
    """
    Example 1: Basic usage with single reference and test image
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Face Verification")
    print("="*70)
    
    # Initialize system
    system = FaceVerificationSystem()
    
    # Setup reference face
    ref_path = "./reference_face.jpg"
    if not os.path.exists(ref_path):
        print(f"[ERROR] Reference image not found: {ref_path}")
        print("[INFO] Please provide 'reference_face.jpg' in the working directory")
        return
    
    if not system.setup_reference(ref_path):
        return
    
    # Verify test face
    test_path = "./test_face.jpg"
    if not os.path.exists(test_path):
        print(f"[ERROR] Test image not found: {test_path}")
        print("[INFO] Please provide 'test_face.jpg' in the working directory")
        return
    
    result = system.verify_face(test_path, threshold=0.75)
    
    if result and not result['error']:
        system.display_results(result)


def example_2_multiple_tests():
    """
    Example 2: Verify multiple test images against a single reference
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Multiple Verifications")
    print("="*70)
    
    system = FaceVerificationSystem()
    
    # Setup reference
    ref_path = "./reference_face.jpg"
    if not system.setup_reference(ref_path):
        return
    
    # Test multiple images
    test_images = ["./test_face_1.jpg", "./test_face_2.jpg", "./test_face_3.jpg"]
    
    results = []
    for test_path in test_images:
        if os.path.exists(test_path):
            result = system.verify_face(test_path, threshold=0.75)
            if result:
                results.append({
                    'image': test_path,
                    'match': result['match'],
                    'similarity': result['similarity'] if not result['error'] else 0.0
                })
    
    # Print summary
    print("\n" + "-"*70)
    print("VERIFICATION SUMMARY")
    print("-"*70)
    for r in results:
        status = "✓ MATCH" if r['match'] else "✗ NO MATCH"
        print(f"{r['image']:30s} | {status:10s} | Similarity: {r['similarity']:.3f}")


def example_3_threshold_analysis():
    """
    Example 3: Analyze how threshold affects verification decision
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Threshold Analysis")
    print("="*70)
    
    system = FaceVerificationSystem()
    
    ref_path = "./reference_face.jpg"
    if not system.setup_reference(ref_path):
        return
    
    test_path = "./test_face.jpg"
    if not os.path.exists(test_path):
        print(f"[ERROR] Test image not found: {test_path}")
        return
    
    # Test with different thresholds
    thresholds = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85]
    
    print("\n" + "-"*70)
    print("THRESHOLD ANALYSIS")
    print("-"*70)
    print(f"{'Threshold':<15} {'Decision':<15} {'Similarity':<15}")
    print("-"*70)
    
    result = system.verify_face(test_path, threshold=0.75)
    
    if result and not result['error']:
        similarity = result['similarity']
        for threshold in thresholds:
            decision = "MATCH ✓" if similarity >= threshold else "NO MATCH ✗"
            print(f"{threshold:<15.2f} {decision:<15} {similarity:<15.4f}")


def example_4_custom_face_processing():
    """
    Example 4: Custom processing - detect and extract features manually
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Custom Face Processing")
    print("="*70)
    
    system = FaceVerificationSystem()
    
    image_path = "./reference_face.jpg"
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Failed to load image: {image_path}")
        return
    
    print(f"\n[INFO] Processing: {image_path}")
    print(f"[INFO] Image shape: {image.shape}")
    
    # Detect face
    face_coords = system.detect_face(image)
    if face_coords is None:
        print("[ERROR] No face detected")
        return
    
    x, y, w, h = face_coords
    print(f"[INFO] Face detected at: x={x}, y={y}, w={w}, h={h}")
    print(f"[INFO] Face area: {w*h} pixels")
    
    # Extract face region
    face_region = image[y:y+h, x:x+w]
    
    # Extract LBP features
    features = system.extract_lbp_features(face_region)
    print(f"[INFO] LBP feature vector shape: {features.shape}")
    print(f"[INFO] Feature vector (first 10 values): {features[:10]}")
    print(f"[INFO] Feature vector statistics:")
    print(f"       - Min: {features.min():.4f}")
    print(f"       - Max: {features.max():.4f}")
    print(f"       - Mean: {features.mean():.4f}")
    print(f"       - Std: {features.std():.4f}")


def create_dummy_images():
    """
    Create dummy test images from webcam if they don't exist.
    This is a helper function for testing.
    """
    print("\n" + "="*70)
    print("Creating Dummy Test Images from Webcam")
    print("="*70)
    
    print("\n[INFO] Press 'c' to capture reference image, 't' for test image, 'q' to quit")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return
    
    reference_captured = False
    test_captured = False
    all_done = False
    
    while not all_done:
        ret, frame = cap.read()
        
        if not ret:
            print("[ERROR] Failed to read from webcam")
            break
        
        # Display instructions
        status_text = "Reference: " + ("✓" if reference_captured else "○")
        status_text += " | Test: " + ("✓" if test_captured else "○")
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'c' for reference, 't' for test, 'q' to quit", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("Capture Images", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c') and not reference_captured:
            cv2.imwrite("reference_face.jpg", frame)
            print("[INFO] Reference image saved: reference_face.jpg")
            reference_captured = True
        
        elif key == ord('t') and not test_captured:
            cv2.imwrite("test_face.jpg", frame)
            print("[INFO] Test image saved: test_face.jpg")
            test_captured = True
        
        elif key == ord('q'):
            all_done = True
    
    cap.release()
    cv2.destroyAllWindows()
    
    if reference_captured and test_captured:
        print("\n[SUCCESS] Both images captured successfully!")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("FACE VERIFICATION SYSTEM - EXAMPLES")
    print("="*70)
    
    # Check if test images exist
    if not os.path.exists("./reference_face.jpg") or not os.path.exists("./test_face.jpg"):
        print("\n[WARNING] Test images not found.")
        print("[INFO] To create test images from webcam, uncomment the line below")
        print("       Recommended: capture your face and another face for testing")
        # Uncomment to capture from webcam:
        # create_dummy_images()
        print("\n[INFO] Alternatively, manually place images:")
        print("       - reference_face.jpg (your reference face)")
        print("       - test_face.jpg (test face for verification)")
    
    # Run examples
    print("\nSelect which example to run:")
    print("1. Basic Face Verification")
    print("2. Multiple Verifications")
    print("3. Threshold Analysis")
    print("4. Custom Face Processing")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    try:
        if choice == "1":
            example_1_basic_usage()
        elif choice == "2":
            example_2_multiple_tests()
        elif choice == "3":
            example_3_threshold_analysis()
        elif choice == "4":
            example_4_custom_face_processing()
        else:
            print("[ERROR] Invalid choice")
    except Exception as e:
        print(f"\n[ERROR] {e}")
