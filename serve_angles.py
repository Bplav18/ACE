import numpy as np
import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
from datetime import datetime

class TennisServeAnalyzer:
    """
    Analyzes tennis serve form by calculating 6 key angles:
    1. Shoulder angle (serving arm)
    2. Elbow angle (serving arm)
    3. Wrist angle (serving arm)
    4. Hip angle (torso rotation)
    5. Knee angle (back leg)
    6. Trunk lean angle
    """
    
    def __init__(self, pose_landmarks):
        """
        Initialize with MediaPipe pose landmarks.
        Assumes right-handed serve (mirror for left-handed).
        """
        self.landmarks = pose_landmarks
        
    def calculate_angle(self, point1, point2, point3):
        """
        Calculate angle between three points (in degrees).
        point2 is the vertex of the angle.
        """
        # Convert to numpy arrays
        p1 = np.array([point1.x, point1.y])
        p2 = np.array([point2.x, point2.y])
        p3 = np.array([point3.x, point3.y])
        
        # Calculate vectors
        vector1 = p1 - p2
        vector2 = p3 - p2
        
        # Calculate angle using dot product
        cos_angle = np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Handle numerical errors
        angle = math.degrees(math.acos(cos_angle))
        
        return angle
    
    def calculate_vertical_angle(self, point1, point2):
        """
        Calculate angle from vertical (useful for trunk lean).
        Returns angle from vertical axis (0° = perfectly vertical).
        """
        dx = point2.x - point1.x
        dy = point2.y - point1.y
        
        # Calculate angle from vertical (y-axis)
        angle = math.degrees(math.atan2(abs(dx), abs(dy)))
        
        return angle
    
    def get_shoulder_angle(self):
        """
        Shoulder angle (serving arm): Angle between torso and upper arm.
        Landmarks: Opposite shoulder (11) -> Serving shoulder (12) -> Serving elbow (14)
        For right-handed serve.
        """
        left_shoulder = self.landmarks[11]
        right_shoulder = self.landmarks[12]
        right_elbow = self.landmarks[14]
        
        angle = self.calculate_angle(left_shoulder, right_shoulder, right_elbow)
        return angle
    
    def get_elbow_angle(self):
        """
        Elbow angle (serving arm): Angle of elbow joint.
        Landmarks: Serving shoulder (12) -> Serving elbow (14) -> Serving wrist (16)
        """
        right_shoulder = self.landmarks[12]
        right_elbow = self.landmarks[14]
        right_wrist = self.landmarks[16]
        
        angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
        return angle
    
    def get_wrist_angle(self):
        """
        Wrist angle (serving arm): Angle of wrist joint.
        Landmarks: Serving elbow (14) -> Serving wrist (16) -> Serving index finger (20)
        """
        right_elbow = self.landmarks[14]
        right_wrist = self.landmarks[16]
        right_index = self.landmarks[20]
        
        angle = self.calculate_angle(right_elbow, right_wrist, right_index)
        return angle
    
    def get_hip_rotation_angle(self):
        """
        Hip rotation angle: Measures torso rotation.
        Calculates angle between hip line and shoulder line.
        """
        left_shoulder = self.landmarks[11]
        right_shoulder = self.landmarks[12]
        left_hip = self.landmarks[23]
        right_hip = self.landmarks[24]
        
        # Calculate shoulder line vector
        shoulder_vector = np.array([right_shoulder.x - left_shoulder.x, 
                                   right_shoulder.y - left_shoulder.y])
        
        # Calculate hip line vector
        hip_vector = np.array([right_hip.x - left_hip.x, 
                              right_hip.y - left_hip.y])
        
        # Calculate angle between vectors
        cos_angle = np.dot(shoulder_vector, hip_vector) / (
            np.linalg.norm(shoulder_vector) * np.linalg.norm(hip_vector))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = math.degrees(math.acos(cos_angle))
        
        return angle
    
    def get_knee_angle(self):
        """
        Knee angle (back leg - right leg for right-handed serve).
        Landmarks: Right hip (24) -> Right knee (26) -> Right ankle (28)
        """
        right_hip = self.landmarks[24]
        right_knee = self.landmarks[26]
        right_ankle = self.landmarks[28]
        
        angle = self.calculate_angle(right_hip, right_knee, right_ankle)
        return angle
    
    def get_trunk_lean_angle(self):
        """
        Trunk lean angle: Measures forward/backward lean of torso.
        Calculates angle from vertical using mid-hip to mid-shoulder.
        0° = perfectly vertical, positive = lean forward/serving direction.
        """
        # Calculate mid points
        mid_shoulder_x = (self.landmarks[11].x + self.landmarks[12].x) / 2
        mid_shoulder_y = (self.landmarks[11].y + self.landmarks[12].y) / 2
        
        mid_hip_x = (self.landmarks[23].x + self.landmarks[24].x) / 2
        mid_hip_y = (self.landmarks[23].y + self.landmarks[24].y) / 2
        
        # Create pseudo-landmarks for calculation
        class Point:
            def __init__(self, x, y):
                self.x = x
                self.y = y
        
        hip_point = Point(mid_hip_x, mid_hip_y)
        shoulder_point = Point(mid_shoulder_x, mid_shoulder_y)
        
        angle = self.calculate_vertical_angle(hip_point, shoulder_point)
        return angle
    
    def get_all_angles(self):
        """
        Get all 6 angles for tennis serve analysis.
        Returns a dictionary with angle names and values.
        """
        angles = {
            'shoulder_angle': self.get_shoulder_angle(),
            'elbow_angle': self.get_elbow_angle(),
            'wrist_angle': self.get_wrist_angle(),
            'hip_rotation': self.get_hip_rotation_angle(),
            'knee_angle': self.get_knee_angle(),
            'trunk_lean': self.get_trunk_lean_angle()
        }
        return angles
    
    def print_analysis(self):
        """
        Print a formatted analysis of all angles.
        """
        angles = self.get_all_angles()
        
        print("\n" + "="*50)
        print("TENNIS SERVE ANALYSIS")
        print("="*50)
        
        print(f"\n1. Shoulder Angle (Serving Arm): {angles['shoulder_angle']:.1f}°")
        print(f"   └─ Ideal range: 80-120° (arm extension)")
        
        print(f"\n2. Elbow Angle (Serving Arm): {angles['elbow_angle']:.1f}°")
        print(f"   └─ Ideal range: 90-120° at trophy position")
        
        print(f"\n3. Wrist Angle: {angles['wrist_angle']:.1f}°")
        print(f"   └─ Ideal range: 150-180° (slight extension)")
        
        print(f"\n4. Hip Rotation: {angles['hip_rotation']:.1f}°")
        print(f"   └─ Ideal range: 20-45° (good rotation)")
        
        print(f"\n5. Knee Angle (Back Leg): {angles['knee_angle']:.1f}°")
        print(f"   └─ Ideal range: 140-170° (slight bend)")
        
        print(f"\n6. Trunk Lean: {angles['trunk_lean']:.1f}°")
        print(f"   └─ Ideal range: 5-20° (forward lean)")
        
        print("\n" + "="*50)
        
        return angles


def analyze_serve_from_detection(detection_result, hand='right'):
    """
    Convenience function to analyze serve from MediaPipe detection result.
    
    Args:
        detection_result: MediaPipe pose detection result
        hand: 'right' or 'left' for serving hand
    
    Returns:
        Dictionary of angles or None if no pose detected
    """
    if not detection_result.pose_landmarks or len(detection_result.pose_landmarks) == 0:
        print("No pose detected!")
        return None
    
    # Get first detected pose
    pose_landmarks = detection_result.pose_landmarks[0]
    
    # Create analyzer
    analyzer = TennisServeAnalyzer(pose_landmarks)
    
    # Print analysis
    angles = analyzer.print_analysis()
    
    return angles


# VIDEO PROCESSING FUNCTIONS

# Define pose connections
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)
]

def draw_landmarks_on_frame(frame, pose_landmarks, angles=None):
    """Draw pose landmarks and connections on a video frame with angle annotations."""
    annotated_frame = frame.copy()
    height, width, _ = annotated_frame.shape
    
    # Draw connections
    for connection in POSE_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
            start_landmark = pose_landmarks[start_idx]
            end_landmark = pose_landmarks[end_idx]
            
            start_point = (int(start_landmark.x * width), int(start_landmark.y * height))
            end_point = (int(end_landmark.x * width), int(end_landmark.y * height))
            
            cv2.line(annotated_frame, start_point, end_point, (0, 255, 0), 2)
    
    # Draw landmarks
    for landmark in pose_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(annotated_frame, (x, y), 5, (0, 0, 255), -1)
    
    # Add angle annotations if provided
    if angles:
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        # Draw semi-transparent background for text
        overlay = annotated_frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 210), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)
        
        cv2.putText(annotated_frame, "SERVE ANALYSIS", (20, y_offset), 
                   font, 0.7, (255, 255, 255), font_thickness)
        y_offset += 30
        
        cv2.putText(annotated_frame, f"Shoulder: {angles['shoulder_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_frame, f"Elbow: {angles['elbow_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_frame, f"Wrist: {angles['wrist_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_frame, f"Hip Rotation: {angles['hip_rotation']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_frame, f"Knee: {angles['knee_angle']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
        y_offset += 25
        
        cv2.putText(annotated_frame, f"Trunk Lean: {angles['trunk_lean']:.1f} deg", 
                   (20, y_offset), font, font_scale, (0, 255, 255), font_thickness)
    
    return annotated_frame

def process_video(input_video_path, output_video_path="output_serve_analysis.mp4", 
                  output_csv_path="serve_angles_timeline.csv"):
    """
    Process a video file and analyze tennis serve angles frame by frame.
    
    Args:
        input_video_path: Path to input video file
        output_video_path: Path to save annotated video
        output_csv_path: Path to save angle data timeline
    """
    
    print(f"Opening video: {input_video_path}")
    cap = cv2.VideoCapture(input_video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video file!")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties:")
    print(f"  - Resolution: {frame_width}x{frame_height}")
    print(f"  - FPS: {fps}")
    print(f"  - Total frames: {total_frames}")
    
    # Initialize pose detector
    print("\nInitializing pose detector...")
    base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        running_mode=vision.RunningMode.VIDEO)
    detector = vision.PoseLandmarker.create_from_options(options)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
    
    # Initialize CSV file
    csv_file = open(output_csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['Frame', 'Time_sec', 'Shoulder_deg', 'Elbow_deg', 'Wrist_deg', 
                         'Hip_Rotation_deg', 'Knee_deg', 'Trunk_Lean_deg'])
    
    frame_count = 0
    poses_detected = 0
    
    print("\nProcessing video frames...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        timestamp_ms = int(frame_count * (1000 / fps))
        
        # Convert frame to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect pose
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)
        
        # Process if pose detected
        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            poses_detected += 1
            pose_landmarks = detection_result.pose_landmarks[0]
            
            # Calculate angles
            analyzer = TennisServeAnalyzer(pose_landmarks)
            angles = analyzer.get_all_angles()
            
            # Draw annotations
            annotated_frame = draw_landmarks_on_frame(frame, pose_landmarks, angles)
            
            # Write to CSV
            time_sec = frame_count / fps
            csv_writer.writerow([
                frame_count,
                f"{time_sec:.3f}",
                f"{angles['shoulder_angle']:.2f}",
                f"{angles['elbow_angle']:.2f}",
                f"{angles['wrist_angle']:.2f}",
                f"{angles['hip_rotation']:.2f}",
                f"{angles['knee_angle']:.2f}",
                f"{angles['trunk_lean']:.2f}"
            ])
        else:
            # No pose detected, use original frame
            annotated_frame = frame
            csv_writer.writerow([frame_count, f"{frame_count/fps:.3f}", 
                               'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A'])
        
        # Write frame to output video
        out.write(annotated_frame)
        
        # Progress indicator
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
    
    # Cleanup
    cap.release()
    out.release()
    csv_file.close()
    detector.close()
    
    print(f"\n{'='*60}")
    print("VIDEO PROCESSING COMPLETE!")
    print(f"{'='*60}")
    print(f"Total frames processed: {frame_count}")
    print(f"Frames with pose detected: {poses_detected} ({poses_detected/frame_count*100:.1f}%)")
    print(f"\nOutputs saved:")
    print(f"  - Annotated video: {output_video_path}")
    print(f"  - Angle timeline data: {output_csv_path}")

def find_key_serve_moments(csv_path):
    """
    Analyze the CSV data to find key moments in the serve.
    Returns frame numbers for trophy position and ball contact.
    """
    print(f"\nAnalyzing serve motion from {csv_path}...")
    
    data = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Elbow_deg'] != 'N/A':
                data.append({
                    'frame': int(row['Frame']),
                    'time': float(row['Time_sec']),
                    'elbow': float(row['Elbow_deg']),
                    'shoulder': float(row['Shoulder_deg'])
                })
    
    if not data:
        print("No valid pose data found in CSV!")
        return
    
    # Find trophy position (minimum elbow angle)
    trophy_frame = min(data, key=lambda x: x['elbow'])
    
    # Find contact point (maximum elbow angle after trophy)
    trophy_idx = next(i for i, d in enumerate(data) if d['frame'] == trophy_frame['frame'])
    contact_candidates = data[trophy_idx:]
    if contact_candidates:
        contact_frame = max(contact_candidates, key=lambda x: x['elbow'])
    else:
        contact_frame = trophy_frame
    
    print(f"\nKey Serve Moments Detected:")
    print(f"{'='*60}")
    print(f"Trophy Position:")
    print(f"  - Frame: {trophy_frame['frame']}")
    print(f"  - Time: {trophy_frame['time']:.2f}s")
    print(f"  - Elbow angle: {trophy_frame['elbow']:.1f}°")
    print(f"  - Shoulder angle: {trophy_frame['shoulder']:.1f}°")
    print(f"\nBall Contact (estimated):")
    print(f"  - Frame: {contact_frame['frame']}")
    print(f"  - Time: {contact_frame['time']:.2f}s")
    print(f"  - Elbow angle: {contact_frame['elbow']:.1f}°")
    print(f"  - Shoulder angle: {contact_frame['shoulder']:.1f}°")
    
    return trophy_frame, contact_frame