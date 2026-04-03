"""
Face Verification System using LBP and Viola-Jones
TP03 - Reconnaissance faciale par LBP et Viola-Jones

This module implements a complete face verification system that:
1. Detects faces using Viola-Jones (Haarcascade)
2. Extracts LBP (Local Binary Patterns) features
3. Compares faces using Euclidean distance
4. Makes verification decisions based on similarity threshold
"""

import cv2
import numpy as np
from scipy.spatial.distance import euclidean
import matplotlib.pyplot as plt
import os
from pathlib import Path


class FaceVerificationSystem:
    """
    A face verification system using Viola-Jones detection and LBP features.
    
    This class provides methods for detecting faces, extracting LBP features,
    and verifying if a test face matches a reference face.
    """
    
    def __init__(self):
        """
        Initialize the face verification system.
        
        Loads the Haarcascade classifier for frontal face detection.
        """
        # Load the Haarcascade classifier
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError("Failed to load Haarcascade classifier")
        
        # Detection parameters (as specified in requirements)
        self.scale_factor = 1.1
        self.min_neighbors = 5
        self.min_size = (30, 30)
        
        # Face preprocessing size
        self.face_size = (128, 128)
        
        # Reference face vector
        self.reference_face_vector = None
        self.reference_image = None
        
        print("[INFO] FaceVerificationSystem initialized successfully")
    
    def detect_face(self, image):
        """
        Detect faces in an image using Viola-Jones method.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image (BGR format from OpenCV)
        
        Returns:
        --------
        tuple : (x, y, w, h) coordinates of the largest face
                or None if no face is detected
        """
        # Convert to grayscale for detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces using Haarcascade
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )
        
        if len(faces) == 0:
            return None
        
        # Select only the largest face (by area)
        if len(faces) > 1:
            # Calculate area for each face
            areas = [w * h for (x, y, w, h) in faces]
            largest_idx = np.argmax(areas)
            face = faces[largest_idx]
        else:
            face = faces[0]
        
        x, y, w, h = face
        return (x, y, w, h)
    
    def _compute_lbp_pixel(self, image, x, y):
        """
        Compute LBP value for a single pixel.
        
        Parameters:
        -----------
        image : np.ndarray
            Input grayscale image
        x, y : int
            Pixel coordinates
        
        Returns:
        --------
        int : LBP value (0-255)
        """
        center = image[y, x]
        
        # Define 8 neighbors in a circular pattern
        # (dx, dy) offsets for the 8 neighbors
        neighbors_offsets = [
            (-1, -1), (0, -1), (1, -1),  # top-left, top, top-right
            (-1, 0),           (1, 0),    # left, right
            (-1, 1),  (0, 1),  (1, 1)     # bottom-left, bottom, bottom-right
        ]
        
        lbp_value = 0
        for idx, (dx, dy) in enumerate(neighbors_offsets):
            neighbor_x = x + dx
            neighbor_y = y + dy
            
            # Check if neighbor is within bounds
            if 0 <= neighbor_x < image.shape[1] and 0 <= neighbor_y < image.shape[0]:
                neighbor = image[neighbor_y, neighbor_x]
                # If neighbor >= center, set bit to 1
                if neighbor >= center:
                    lbp_value |= (1 << idx)
        
        return lbp_value
    
    def _compute_lbp_image(self, image):
        """
        Compute LBP for entire image.
        
        Parameters:
        -----------
        image : np.ndarray
            Input grayscale image
        
        Returns:
        --------
        np.ndarray : LBP image
        """
        height, width = image.shape
        lbp_image = np.zeros((height, width), dtype=np.uint8)
        
        # Compute LBP for each pixel (skip borders)
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                lbp_image[y, x] = self._compute_lbp_pixel(image, x, y)
        
        return lbp_image
    
    def extract_lbp_features(self, face_image):
        """
        Extract LBP (Local Binary Patterns) features from a face image.
        
        Parameters:
        -----------
        face_image : np.ndarray
            Face image (BGR format)
        
        Returns:
        --------
        np.ndarray : Normalized LBP histogram (256 bins)
        """
        # Convert to grayscale
        gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        # Resize to standard size (128x128)
        resized_face = cv2.resize(gray_face, self.face_size)
        
        # Compute LBP image
        lbp_image = self._compute_lbp_image(resized_face)
        
        # Compute histogram (256 bins for LBP values 0-255)
        histogram = cv2.calcHist(
            [lbp_image],
            [0],
            None,
            [256],
            [0, 256]
        )
        
        # Normalize histogram
        histogram = cv2.normalize(histogram, histogram).flatten()
        
        return histogram
    
    def setup_reference(self, image_path):
        """
        Initialize the system with a reference face image.
        
        Parameters:
        -----------
        image_path : str
            Path to the reference face image
        
        Returns:
        --------
        bool : True if setup successful, False otherwise
        """
        # Load image
        if not os.path.exists(image_path):
            print(f"[ERROR] Reference image not found: {image_path}")
            return False
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"[ERROR] Failed to load image: {image_path}")
            return False
        
        print(f"[INFO] Loading reference image: {image_path}")
        
        # Detect face
        face_coords = self.detect_face(image)
        if face_coords is None:
            print("[ERROR] No face detected in reference image")
            return False
        
        # Extract face region
        x, y, w, h = face_coords
        reference_face = image[y:y+h, x:x+w]
        
        # Extract LBP features
        self.reference_face_vector = self.extract_lbp_features(reference_face)
        self.reference_image = image.copy()
        self.reference_face_coords = face_coords
        
        print(f"[INFO] Reference face detected and LBP features extracted")
        print(f"[INFO] Face coordinates: x={x}, y={y}, w={w}, h={h}")
        
        return True
    
    def verify_face(self, image_path, threshold=0.75):
        """
        Verify if a test face matches the reference face.
        
        Parameters:
        -----------
        image_path : str
            Path to the test face image
        threshold : float
            Similarity threshold for decision (0-1, default=0.75)
        
        Returns:
        --------
        dict : Dictionary with verification results containing:
            - 'match': bool (True if match, False otherwise)
            - 'similarity': float (similarity score 0-1)
            - 'distance': float (Euclidean distance)
            - 'test_coords': tuple (x, y, w, h) of detected face
            - 'test_image': np.ndarray (test image with annotations)
        """
        if self.reference_face_vector is None:
            print("[ERROR] Reference face not set. Call setup_reference() first.")
            return None
        
        # Load image
        if not os.path.exists(image_path):
            print(f"[ERROR] Test image not found: {image_path}")
            return None
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"[ERROR] Failed to load image: {image_path}")
            return None
        
        print(f"\n[INFO] Verifying test image: {image_path}")
        
        # Detect face
        face_coords = self.detect_face(image)
        if face_coords is None:
            print("[ERROR] No face detected in test image")
            result = {
                'match': False,
                'similarity': 0.0,
                'distance': float('inf'),
                'test_coords': None,
                'test_image': image.copy(),
                'error': 'No face detected'
            }
            return result
        
        # Extract face region
        x, y, w, h = face_coords
        test_face = image[y:y+h, x:x+w]
        
        # Extract LBP features
        test_face_vector = self.extract_lbp_features(test_face)
        
        # Calculate Euclidean distance
        distance = euclidean(self.reference_face_vector, test_face_vector)
        
        # Convert distance to similarity (inverted and normalized)
        # Using: similarity = 1 - distance (distance is normalized to 0-1 range)
        similarity = max(0.0, 1.0 - distance)
        
        # Make decision based on threshold
        match = similarity >= threshold
        
        # Print results
        print(f"[INFO] Face coordinates: x={x}, y={y}, w={w}, h={h}")
        print(f"[INFO] Euclidean distance: {distance:.4f}")
        print(f"[INFO] Similarity score: {similarity:.4f}")
        print(f"[INFO] Threshold: {threshold:.2f}")
        print(f"[RESULT] Decision: {'MATCH ✓' if match else 'NO MATCH ✗'}")
        
        # Create annotated image
        annotated_image = image.copy()
        color = (0, 255, 0) if match else (0, 0, 255)  # Green for match, Red for no match
        status = "MATCH" if match else "NO MATCH"
        
        # Draw rectangle around face
        cv2.rectangle(annotated_image, (x, y), (x+w, y+h), color, 2)
        
        # Add status text
        cv2.putText(
            annotated_image,
            f"{status} (Sim: {similarity:.3f})",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )
        
        return {
            'match': match,
            'similarity': similarity,
            'distance': distance,
            'test_coords': face_coords,
            'test_image': annotated_image,
            'test_face_vector': test_face_vector,
            'error': None
        }
    
    def display_results(self, result):
        """
        Display the verification results with images side by side.
        
        Parameters:
        -----------
        result : dict
            Result dictionary from verify_face()
        """
        # Create figure with subplots
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Display reference image
        ref_img_rgb = cv2.cvtColor(self.reference_image, cv2.COLOR_BGR2RGB)
        x, y, w, h = self.reference_face_coords
        
        axes[0].imshow(ref_img_rgb)
        axes[0].set_title("Reference Face", fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Draw rectangle on reference image
        rect_ref = plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='blue', facecolor='none')
        axes[0].add_patch(rect_ref)
        
        # Display test image
        test_img_rgb = cv2.cvtColor(result['test_image'], cv2.COLOR_BGR2RGB)
        axes[1].imshow(test_img_rgb)
        
        # Determine color and title based on result
        if result['error']:
            title = f"Test Face - ERROR: {result['error']}"
            color = 'red'
        else:
            match_status = "✓ MATCH" if result['match'] else "✗ NO MATCH"
            title = f"Test Face - {match_status}\nSimilarity: {result['similarity']:.3f}"
            color = 'green' if result['match'] else 'red'
        
        axes[1].set_title(title, fontsize=14, fontweight='bold', color=color)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()


def main():
    """
    Main program demonstrating the face verification system.
    
    This function:
    1. Initializes the FaceVerificationSystem
    2. Loads and sets up a reference face
    3. Verifies a test face against the reference
    4. Displays results with visualization
    """
    print("=" * 70)
    print("FACE VERIFICATION SYSTEM - LBP + Viola-Jones")
    print("=" * 70)
    
    # Initialize the system
    system = FaceVerificationSystem()
    
    # Define image paths (you need to provide these)
    # For demonstration, we'll use placeholder paths
    reference_image_path = "./reference_face.jpg"
    test_image_path = "./test_face.jpg"
    
    print("\n[STEP 1] Setting up reference face...")
    print("-" * 70)
    
    # Setup reference face
    if not system.setup_reference(reference_image_path):
        print("\n[ERROR] Failed to setup reference face.")
        print("[TIP] Ensure you have placed 'reference_face.jpg' in the script directory.")
        return
    
    print("\n[STEP 2] Verifying test face...")
    print("-" * 70)
    
    # Verify test face with default threshold (0.75)
    result = system.verify_face(test_image_path, threshold=0.75)
    
    if result is None:
        print("\n[ERROR] Verification failed.")
        return
    
    if result['error']:
        print(f"\n[ERROR] {result['error']}")
    else:
        print("\n[STEP 3] Displaying results...")
        print("-" * 70)
        system.display_results(result)
    
    print("\n" + "=" * 70)
    print("Face verification completed.")
    print("=" * 70)


def test_with_sample_images():
    """
    Test function for demonstration with sample-like behavior.
    
    This can be used for testing without actual images.
    """
    print("=" * 70)
    print("FACE VERIFICATION SYSTEM - Test Mode")
    print("=" * 70)
    
    system = FaceVerificationSystem()
    
    print("\n[INFO] System initialized successfully.")
    print("[INFO] Methods available:")
    print("  - detect_face(image): Detect faces using Viola-Jones")
    print("  - extract_lbp_features(face_image): Extract LBP features")
    print("  - setup_reference(image_path): Setup reference face")
    print("  - verify_face(image_path, threshold): Verify test face")
    print("  - display_results(result): Display verification results")
    print("\n[INFO] To use the system:")
    print("  1. Place reference_face.jpg in the script directory")
    print("  2. Place test_face.jpg in the script directory")
    print("  3. Call main() function")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    # Run test mode if images are not found
    try:
        main()
    except FileNotFoundError:
        print("\n[WARNING] Sample images not found. Running in test mode...")
        test_with_sample_images()
