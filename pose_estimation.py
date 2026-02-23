import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from serve_angles import analyze_serve_from_detection, TennisServeAnalyzer

# Define pose connections
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)
]

def detect_best_orientation(image_path, detector):
    """
    Try all 4 orientations and pick the one where the person is most upright.
    Returns the best rotation angle.
    """
    rotations = [
        (0, None),  # No rotation
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE)
    ]
    
    best_score = -1
    best_rotation = None
    best_angle = 0
    
    original_img = cv2.imread(image_path)
    
    for angle, rotation_code in rotations:
        # Rotate image
        if rotation_code is None:
            test_img = original_img.copy()
        else:
            test_img = cv2.rotate(original_img, rotation_code)
        
        # Save temporarily
        cv2.imwrite("temp_test.jpg", test_img)
        
        # Try to detect pose
        try:
            image = mp.Image.create_from_file("temp_test.jpg")
            detection_result = detector.detect(image)
            
            if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                # Calculate "uprightness" score
                score = calculate_upright_score(detection_result.pose_landmarks[0])
                
                print(f"Rotation {angle}°: score = {score:.3f}")
                
                if score > best_score:
                    best_score = score
                    best_rotation = rotation_code
                    best_angle = angle
        except:
            continue
    
    print(f"\nBest orientation: {best_angle}° rotation (score: {best_score:.3f})")
    return best_rotation

def calculate_upright_score(pose_landmarks):
    """
    Calculate how upright a person is based on pose landmarks.
    Higher score = more upright (head above feet).
    """
    # Key landmarks:
    # 0 = nose
    # 11, 12 = shoulders
    # 23, 24 = hips
    # 27, 28 = ankles
    
    # Get vertical positions (y-coordinate, 0 is top)
    nose_y = pose_landmarks[0].y
    
    # Average shoulder position
    shoulder_y = (pose_landmarks[11].y + pose_landmarks[12].y) / 2
    
    # Average hip position
    hip_y = (pose_landmarks[23].y + pose_landmarks[24].y) / 2
    
    # Average ankle position
    ankle_y = (pose_landmarks[27].y + pose_landmarks[28].y) / 2
    
    # In correct orientation: nose < shoulders < hips < ankles (y increases downward)
    score = 0.0
    
    # Check head is above shoulders
    if nose_y < shoulder_y:
        score += 1.0
    else:
        score -= 1.0
    
    # Check shoulders are above hips
    if shoulder_y < hip_y:
        score += 1.0
    else:
        score -= 1.0
    
    # Check hips are above ankles
    if hip_y < ankle_y:
        score += 1.0
    else:
        score -= 1.0
    
    # Bonus: Check vertical alignment (person should be more vertical than horizontal)
    height = abs(ankle_y - nose_y)
    width = abs(pose_landmarks[11].x - pose_landmarks[12].x)  # Shoulder width
    
    if height > width:
        score += 0.5
    
    return score

def draw_landmarks_on_image(rgb_image, detection_result, angles=None):
    """Draw pose landmarks and connections on the image, optionally with angle annotations."""
    annotated_image = np.copy(rgb_image)
    height, width, _ = annotated_image.shape
    
    for pose_landmarks in detection_result.pose_landmarks:
        # Draw connections
        for connection in POSE_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                start_landmark = pose_landmarks[start_idx]
                end_landmark = pose_landmarks[end_idx]
                
                start_point = (int(start_landmark.x * width), int(start_landmark.y * height))
                end_point = (int(end_landmark.x * width), int(end_landmark.y * height))
                
                cv2.line(annotated_image, start_point, end_point, (0, 255, 0), 2)
        
        # Draw landmarks
        for landmark in pose_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(annotated_image, (x, y), 5, (0, 0, 255), -1)
    
    # Add angle annotations if provided
    if angles:
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        # Draw semi-transparent background for text
        overlay = annotated_image.copy()
        cv2.rectangle(overlay, (10, 10), (350, 210), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated_image, 0.4, 0, annotated_image)
        
        cv2.putText(annotated_image, "SERVE ANALYSIS", (20, y_offset), 
                   font, 0.7, (255, 255, 255), font_thickness)
        y_offset += 30
        
        cv2.putText(annotated_image, f"Shoulder: {angles['shoulder_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_image, f"Elbow: {angles['elbow_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_image, f"Wrist: {angles['wrist_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_image, f"Hip Rotation: {angles['hip_rotation']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_image, f"Knee: {angles['knee_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_image, f"Trunk Lean: {angles['trunk_lean']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
    
    return annotated_image

# MAIN EXECUTION
input_filename = "tennis_serve.jpg"  

print("Creating pose detector...")
base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=True)
detector = vision.PoseLandmarker.create_from_options(options)

print("\nDetecting best orientation...")
best_rotation = detect_best_orientation(input_filename, detector)

# Apply the best rotation
original_img = cv2.imread(input_filename)
if best_rotation is not None:
    rotated_img = cv2.rotate(original_img, best_rotation)
else:
    rotated_img = original_img

# Save the correctly oriented image
cv2.imwrite("corrected_image.jpg", rotated_img)

# Now run pose detection on the correctly oriented image
print("\nRunning pose detection on corrected image...")
image = mp.Image.create_from_file("corrected_image.jpg")
detection_result = detector.detect(image)

print(f"Found {len(detection_result.pose_landmarks)} pose(s)")

# ANALYZE TENNIS SERVE ANGLES
print("\nAnalyzing tennis serve angles...")
angles = analyze_serve_from_detection(detection_result, hand='right')

# Visualize with angles
annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result, angles)
annotated_image_bgr = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)

# Display
cv2.imshow('Tennis Serve Analysis', annotated_image_bgr)
print("\nPress any key to close the window...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save
cv2.imwrite('output_pose_with_angles.jpg', annotated_image_bgr)
print("Analysis complete! Output saved as 'output_pose_with_angles.jpg'")

# Optional: Visualize segmentation mask
if detection_result.segmentation_masks:
    segmentation_mask = detection_result.segmentation_masks[0].numpy_view()
    segmentation_mask = np.squeeze(segmentation_mask)
    visualized_mask = (segmentation_mask * 255).astype(np.uint8)
    cv2.imwrite('segmentation_mask.jpg', visualized_mask)
    print("Segmentation mask saved as 'segmentation_mask.jpg'")

# Export angles to a text file
if angles:
    with open('serve_angles.txt', 'w') as f:
        f.write("TENNIS SERVE ANGLE ANALYSIS\n")
        f.write("="*50 + "\n\n")
        for angle_name, angle_value in angles.items():
            f.write(f"{angle_name}: {angle_value:.2f}°\n")
    print("Angles exported to 'serve_angles.txt'")