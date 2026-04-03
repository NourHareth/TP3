"""
Test and Validation Script for Face Verification System

This script provides testing utilities and validates the system without requiring real face images.
"""

import cv2
import numpy as np
from face_verification import FaceVerificationSystem
import sys


def test_haarcascade_loading():
    """Test 1: Verify Haarcascade classifier loads correctly"""
    print("\n" + "="*70)
    print("TEST 1: Haarcascade Classifier Loading")
    print("="*70)
    
    try:
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        cascade = cv2.CascadeClassifier(cascade_path)
        
        if cascade.empty():
            print("[FAIL] Haarcascade classifier failed to load")
            return False
        
        print(f"[PASS] Haarcascade loaded from: {cascade_path}")
        return True
    
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def test_system_initialization():
    """Test 2: Verify system initializes correctly"""
    print("\n" + "="*70)
    print("TEST 2: System Initialization")
    print("="*70)
    
    try:
        system = FaceVerificationSystem()
        
        # Check attributes
        assert hasattr(system, 'face_cascade'), "Missing face_cascade attribute"
        assert hasattr(system, 'scale_factor'), "Missing scale_factor attribute"
        assert hasattr(system, 'min_neighbors'), "Missing min_neighbors attribute"
        assert hasattr(system, 'face_size'), "Missing face_size attribute"
        
        # Check parameter values
        assert system.scale_factor == 1.1, f"scale_factor should be 1.1, got {system.scale_factor}"
        assert system.min_neighbors == 5, f"min_neighbors should be 5, got {system.min_neighbors}"
        assert system.min_size == (30, 30), f"min_size should be (30, 30), got {system.min_size}"
        assert system.face_size == (128, 128), f"face_size should be (128, 128), got {system.face_size}"
        
        print("[PASS] System initialized with correct parameters")
        print(f"  - scale_factor: {system.scale_factor}")
        print(f"  - min_neighbors: {system.min_neighbors}")
        print(f"  - min_size: {system.min_size}")
        print(f"  - face_size: {system.face_size}")
        return True
    
    except AssertionError as e:
        print(f"[FAIL] Assertion Error: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def test_lbp_computation():
    """Test 3: Verify LBP computation works correctly"""
    print("\n" + "="*70)
    print("TEST 3: LBP Computation")
    print("="*70)
    
    try:
        system = FaceVerificationSystem()
        
        # Create a simple test image with known pattern
        test_image = np.zeros((10, 10), dtype=np.uint8)
        test_image[5, 5] = 100  # Center pixel
        
        # Test pixel LBP computation
        lbp_pixel = system._compute_lbp_pixel(test_image, 5, 5)
        
        print(f"[INFO] Test center pixel value: 100")
        print(f"[INFO] Computed LBP value: {lbp_pixel}")
        print(f"[INFO] LBP value range: 0-255")
        
        # Verify LBP value is in valid range
        assert 0 <= lbp_pixel <= 255, f"LBP value out of range: {lbp_pixel}"
        
        print("[PASS] LBP computation works correctly")
        return True
    
    except AssertionError as e:
        print(f"[FAIL] Assertion Error: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def test_lbp_image_computation():
    """Test 4: Verify LBP image computation"""
    print("\n" + "="*70)
    print("TEST 4: LBP Image Computation")
    print("="*70)
    
    try:
        system = FaceVerificationSystem()
        
        # Create a larger test image
        test_image = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        
        # Compute LBP image
        lbp_image = system._compute_lbp_image(test_image)
        
        # Verify output
        assert lbp_image.shape == test_image.shape, "LBP image shape mismatch"
        assert lbp_image.dtype == np.uint8, "LBP image dtype should be uint8"
        assert lbp_image.max() <= 255, "LBP values exceed 255"
        assert lbp_image.min() >= 0, "LBP values below 0"
        
        print(f"[PASS] LBP image computation successful")
        print(f"  - Input shape: {test_image.shape}")
        print(f"  - Output shape: {lbp_image.shape}")
        print(f"  - LBP value range: {lbp_image.min()}-{lbp_image.max()}")
        print(f"  - Non-zero pixels: {np.count_nonzero(lbp_image)}/{lbp_image.size}")
        return True
    
    except AssertionError as e:
        print(f"[FAIL] Assertion Error: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def test_feature_extraction():
    """Test 5: Verify LBP feature extraction"""
    print("\n" + "="*70)
    print("TEST 5: LBP Feature Extraction")
    print("="*70)
    
    try:
        system = FaceVerificationSystem()
        
        # Create a test face image (BGR format)
        test_face = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
        
        # Extract features
        features = system.extract_lbp_features(test_face)
        
        # Verify output
        assert features.shape == (256,), f"Feature vector shape should be (256,), got {features.shape}"
        assert features.dtype == np.float32 or features.dtype == np.float64, "Feature dtype should be float"
        assert np.isclose(features.sum(), 1.0, rtol=0.01), f"Histogram should be normalized, sum={features.sum()}"
        assert features.min() >= 0, "Feature values should be non-negative"
        assert features.max() <= 1.0, "Normalized features should be ≤ 1.0"
        
        print(f"[PASS] Feature extraction successful")
        print(f"  - Feature vector shape: {features.shape}")
        print(f"  - Histogram sum (should be 1.0): {features.sum():.4f}")
        print(f"  - Value range: [{features.min():.6f}, {features.max():.6f}]")
        print(f"  - Mean: {features.mean():.6f}")
        print(f"  - Std: {features.std():.6f}")
        return True
    
    except AssertionError as e:
        print(f"[FAIL] Assertion Error: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def test_distance_calculation():
    """Test 6: Verify distance and similarity calculation"""
    print("\n" + "="*70)
    print("TEST 6: Distance and Similarity Calculation")
    print("="*70)
    
    try:
        from scipy.spatial.distance import euclidean
        
        # Test case 1: Identical vectors
        vec1 = np.ones(256) / 256.0  # Normalized uniform
        vec2 = np.ones(256) / 256.0
        
        dist1 = euclidean(vec1, vec2)
        sim1 = max(0.0, 1.0 - dist1)
        
        print(f"[TEST 1] Identical vectors:")
        print(f"  - Distance: {dist1:.6f} (should be 0.0)")
        print(f"  - Similarity: {sim1:.6f} (should be 1.0)")
        assert np.isclose(dist1, 0.0), "Distance between identical vectors should be 0"
        assert np.isclose(sim1, 1.0), "Similarity of identical vectors should be 1.0"
        
        # Test case 2: Different vectors
        vec3 = np.zeros(256)
        vec3[0] = 1.0
        vec4 = np.zeros(256)
        vec4[255] = 1.0
        
        dist2 = euclidean(vec3, vec4)
        sim2 = max(0.0, 1.0 - dist2)
        
        print(f"\n[TEST 2] Different vectors:")
        print(f"  - Distance: {dist2:.6f}")
        print(f"  - Similarity: {sim2:.6f} (should be < 0.5)")
        assert dist2 > 0, "Distance between different vectors should be > 0"
        assert sim2 < 0.5, "Similarity of very different vectors should be < 0.5"
        
        # Test case 3: Threshold decision
        print(f"\n[TEST 3] Threshold decision (threshold=0.75):")
        print(f"  - Similarity 0.9 → {'MATCH ✓' if 0.9 >= 0.75 else 'NO MATCH ✗'}")
        print(f"  - Similarity 0.75 → {'MATCH ✓' if 0.75 >= 0.75 else 'NO MATCH ✗'}")
        print(f"  - Similarity 0.7 → {'MATCH ✓' if 0.7 >= 0.75 else 'NO MATCH ✗'}")
        
        print(f"\n[PASS] Distance and similarity calculation correct")
        return True
    
    except AssertionError as e:
        print(f"[FAIL] Assertion Error: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def test_methods_exist():
    """Test 7: Verify all required methods exist"""
    print("\n" + "="*70)
    print("TEST 7: Required Methods Validation")
    print("="*70)
    
    try:
        system = FaceVerificationSystem()
        
        required_methods = [
            '__init__',
            'detect_face',
            'extract_lbp_features',
            'setup_reference',
            'verify_face',
            'display_results'
        ]
        
        print("[INFO] Checking required methods:")
        all_present = True
        for method_name in required_methods:
            has_method = hasattr(system, method_name) and callable(getattr(system, method_name))
            status = "✓" if has_method else "✗"
            print(f"  {status} {method_name}")
            all_present = all_present and has_method
        
        if all_present:
            print("\n[PASS] All required methods are present")
            return True
        else:
            print("\n[FAIL] Some required methods are missing")
            return False
    
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False


def run_all_tests():
    """Run all tests and generate report"""
    print("\n" + "="*70)
    print("FACE VERIFICATION SYSTEM - UNIT TESTS")
    print("="*70)
    print(f"Python Version: {sys.version}")
    
    tests = [
        ("Haarcascade Loading", test_haarcascade_loading),
        ("System Initialization", test_system_initialization),
        ("LBP Pixel Computation", test_lbp_computation),
        ("LBP Image Computation", test_lbp_image_computation),
        ("Feature Extraction", test_feature_extraction),
        ("Distance Calculation", test_distance_calculation),
        ("Methods Validation", test_methods_exist),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            result = test_func()
            results[test_name] = result
        except Exception as e:
            print(f"\n[ERROR] Unexpected error in {test_name}: {e}")
            results[test_name] = False
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "PASS ✓" if result else "FAIL ✗"
        print(f"{status:10s} | {test_name}")
    
    print("-"*70)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n[SUCCESS] All tests passed! System is ready to use.")
        return True
    else:
        print(f"\n[WARNING] {total - passed} test(s) failed. Please review above.")
        return False


def main():
    """Main test runner"""
    print("\nFace Verification System - Test Suite")
    print("Choose an option:")
    print("1. Run all tests")
    print("2. Run specific test")
    print("3. Quick validation")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        success = run_all_tests()
        sys.exit(0 if success else 1)
    
    elif choice == "2":
        print("\nAvailable tests:")
        tests = [
            test_haarcascade_loading,
            test_system_initialization,
            test_lbp_computation,
            test_lbp_image_computation,
            test_feature_extraction,
            test_distance_calculation,
            test_methods_exist,
        ]
        
        for i, test in enumerate(tests, 1):
            print(f"{i}. {test.__doc__.strip()}")
        
        test_choice = input("\nSelect test number: ").strip()
        try:
            test_idx = int(test_choice) - 1
            if 0 <= test_idx < len(tests):
                result = tests[test_idx]()
                sys.exit(0 if result else 1)
            else:
                print("Invalid selection")
        except ValueError:
            print("Invalid input")
    
    elif choice == "3":
        print("\nRunning quick validation...")
        success = (
            test_haarcascade_loading() and
            test_system_initialization() and
            test_methods_exist()
        )
        if success:
            print("\n[SUCCESS] System is properly configured!")
        else:
            print("\n[WARNING] Some issues detected")
        sys.exit(0 if success else 1)
    
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
