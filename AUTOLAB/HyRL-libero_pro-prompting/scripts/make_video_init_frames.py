import cv2
import os
import re
from pathlib import Path
import tyro

def create_summary_video(root_dir: str, output_file: str = "init_frames.mp4", fps: int = 10) -> None:
    """
    Creates a summary video by taking the first frame of every mp4 file found recursively in root_dir.
    Sorts files by trial number found in the path.
    Overlays the trial number on the bottom right of the video.
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Directory {root_dir} does not exist.")
        return

    # Find all mp4 files
    print(f"Searching for .mp4 files in {root_dir}...")
    mp4_files = []
    # Using os.walk to find files recursively
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.lower().endswith(".mp4"):
                full_path = os.path.join(root, file)
                # Filter out existing summary videos to avoid recursion loop if running in same dir
                if "summary" in file.lower():
                    continue
                mp4_files.append(full_path)

    if not mp4_files:
        print(f"No mp4 files found in {root_dir}")
        return

    # Extract trial numbers and sort
    # We look for pattern "trial_XX" in the path
    def get_trial_key(path):
        # Search for trial_NUMBER
        match = re.search(r'trial_(\d+)', path)
        if match:
            return int(match.group(1))
        # If not found, try to find just a number in the parent folder name
        parent = os.path.basename(os.path.dirname(path))
        match = re.search(r'(\d+)', parent)
        if match:
            return int(match.group(1))
        
        # Fallback: use the filename itself if it has a number
        match = re.search(r'(\d+)', os.path.basename(path))
        if match:
             return int(match.group(1))
             
        return 999999 # Fallback to end of list

    # Sort files
    mp4_files.sort(key=get_trial_key)
    
    print(f"Found {len(mp4_files)} videos. Processing...")
    
    # Read first frame of first video to get dimensions
    cap = cv2.VideoCapture(mp4_files[0])
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"Error: Could not read first frame of {mp4_files[0]}")
        return

    height, width, layers = frame.shape
    size = (width, height)
    print(f"Video resolution: {width}x{height}")
    
    # Initialize video writer
    # Use avc1 codec (H.264)
    # If avc1 fails, fallback to mp4v
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    output_path = Path(root_dir) / output_file
    
    # Try initializing writer
    out = cv2.VideoWriter(str(output_path), fourcc, fps, size)
    
    if not out.isOpened():
        print("Warning: Could not open VideoWriter with 'avc1' codec. Falling back to 'mp4v'.")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, size)
        
    if not out.isOpened():
         print("Error: Could not open VideoWriter with either 'avc1' or 'mp4v'. Check your opencv installation.")
         return
    
    count = 0
    for file_path in mp4_files:
        trial_num = get_trial_key(file_path)
        cap = cv2.VideoCapture(file_path)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            # Resize if necessary (in case some videos have different resolutions)
            if frame.shape[0] != height or frame.shape[1] != width:
                frame = cv2.resize(frame, size)

            # Add text
            text = f"Trial {trial_num}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            color = (255, 255, 255) # White
            thickness = 2
            
            # Get text size
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            # Bottom right coordinates
            # Margin from edges
            margin = 20
            x = width - text_width - margin
            y = height - margin
            
            # Ensure text is within bounds
            if x < 0: x = 0
            if y < 0: y = height - baseline
            
            # Draw black background rectangle for text readability
            # coords: top-left, bottom-right
            cv2.rectangle(frame, 
                          (x - 10, y - text_height - 10), 
                          (x + text_width + 10, y + baseline + 10), 
                          (0, 0, 0), # Black
                          -1) # Filled
            
            cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
            
            out.write(frame)
            count += 1
            if count % 10 == 0:
                print(f"Processed {count}/{len(mp4_files)} frames...")
        else:
            print(f"Warning: Failed to read {file_path}")

    out.release()
    print(f"Done! Saved summary video to {output_path}")

if __name__ == "__main__":
    tyro.cli(create_summary_video)

    # parser = argparse.ArgumentParser(description="Create a summary video from first frames of videos in a directory.")
    # parser.add_argument("root_dir", help="Root directory to search for videos")
    # parser.add_argument("--output", default="summary.mp4", help="Output video file path")
    # parser.add_argument("--fps", type=int, default=4, help="Frames per second for output video (default: 4)")
