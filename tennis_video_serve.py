import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from serve_angles import TennisServeAnalyzer
import csv
from datetime import datetime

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
    print(f"\nYou can now:")
    print(f"  1. Watch the annotated video")
    print(f"  2. Analyze the CSV data in Excel/Python")
    print(f"  3. Create graphs of angle changes over time")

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

# MAIN EXECUTION
if __name__ == "__main__":
    import sys
    
    # Get input video path
    if len(sys.argv) > 1:
        input_video = sys.argv[1]
    else:
        # Default filename
        input_video = "tennis_serve.mp4"
        print(f"No video file specified, using default: {input_video}")
        print(f"Usage: python video_serve_analysis.py <video_file.mp4>\n")
    
    # Set output paths
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_video = f"serve_analysis_{timestamp}.mp4"
    output_csv = f"serve_angles_{timestamp}.csv"
    
    # Process the video
    process_video(input_video, output_video, output_csv)
    
    # Find key moments
    try:
        find_key_serve_moments(output_csv)
    except Exception as e:
        print(f"\nCould not analyze key moments: {e}")
    
    print(f"\n{'='*60}")
    print("All done! 🎾")
    print(f"{'='*60}")