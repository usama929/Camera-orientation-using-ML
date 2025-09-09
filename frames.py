import cv2
import os

def extract_frames(video_path, output_folder, skip_frames=1):
    # Ensure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Open the video file
    video = cv2.VideoCapture(video_path)
    count = 0
    frame_idx = 0  # Frame index across the entire video

    success, frame = video.read()
    while success:
        # Save frames at intervals defined by 'skip_frames'
        if frame_idx % skip_frames == 0:
            frame_filename = f"frame_{count:06d}.png"
            frame_path = os.path.join(output_folder, frame_filename)
            cv2.imwrite(frame_path, frame)
            count += 1
        
        # Read the next frame from the video
        success, frame = video.read()
        frame_idx += 1

    # Release the video after the frames have been extracted
    video.release()
    print(f"Extracted {count} frames to {output_folder}")

# Parameters
video_path = 'PyTorch3D_Dataset (1).mp4'  
output_folder = 'frames'  
skip_frames = 10  

# Extract the frames
extract_frames(video_path, output_folder, skip_frames)
