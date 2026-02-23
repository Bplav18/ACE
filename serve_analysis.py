#!/usr/bin/env python3
"""
Universal Tennis Serve Analyzer
Automatically detects if input is an image or video and processes accordingly.
"""

import os
import sys

def get_file_type(filepath):
    """Determine if file is image or video based on extension."""
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v']
    
    ext = os.path.splitext(filepath)[1].lower()
    
    if ext in image_extensions:
        return 'image'
    elif ext in video_extensions:
        return 'video'
    else:
        return 'unknown'

def main():
    print("="*60)
    print("TENNIS SERVE ANALYZER")
    print("Supports both images and videos")
    print("="*60)
    
    # Get input file
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        print("\nUsage: python analyze_serve.py <file.jpg|file.mp4>")
        print("\nLooking for default files...")
        
        # Try to find a default file
        possible_files = ['tennis_serve.mp4', 'tennis_serve.jpg', 
                         'serve.mp4', 'serve.jpg']
        
        input_file = None
        for f in possible_files:
            if os.path.exists(f):
                input_file = f
                print(f"Found: {f}")
                break
        
        if not input_file:
            print("\nNo input file found!")
            print("Please specify: python analyze_serve.py <your_file>")
            sys.exit(1)
    
    # Check if file exists
    if not os.path.exists(input_file):
        print(f"\nError: File '{input_file}' not found!")
        sys.exit(1)
    
    # Determine file type
    file_type = get_file_type(input_file)
    
    if file_type == 'unknown':
        print(f"\nError: Unsupported file type for '{input_file}'")
        print("Supported formats:")
        print("  Images: .jpg, .jpeg, .png, .bmp, .tiff, .webp")
        print("  Videos: .mp4, .avi, .mov, .mkv, .flv, .wmv, .m4v")
        sys.exit(1)
    
    print(f"\nDetected file type: {file_type.upper()}")
    print(f"Processing: {input_file}")
    print()
    
    # Process based on type
    if file_type == 'image':
        print("Running IMAGE analysis...")
        print("-" * 60)
        import pose_estimation
        # The image script will run automatically when imported
        # We need to modify it slightly, so let's run it differently
        os.system(f'python pose_detection_with_angles.py "{input_file}"')
        
    elif file_type == 'video':
        print("Running VIDEO analysis...")
        print("-" * 60)
        from serve_angles import process_video, find_key_serve_moments
        from datetime import datetime
        
        # Generate output filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_video = f"serve_analysis_{timestamp}.mp4"
        output_csv = f"serve_angles_{timestamp}.csv"
        
        # Process video
        process_video(input_file, output_video, output_csv)
        
        # Find key moments
        try:
            find_key_serve_moments(output_csv)
        except Exception as e:
            print(f"\nCould not analyze key moments: {e}")
    
    print("\n" + "="*60)
    print("Analysis complete! 🎾")
    print("="*60)

if __name__ == "__main__":
    main()