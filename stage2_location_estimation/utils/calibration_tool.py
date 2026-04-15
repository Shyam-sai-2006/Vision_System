import cv2
import numpy as np
import json
import os
from pathlib import Path

# Global variables for the click event
clicked_points = []

def mouse_callback(event, x, y, flags, param):
    global clicked_points
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append([x, y])
        print(f"Point {len(clicked_points)} captured: ({x}, {y})")

def calibrate_classroom(image_path, config_path):
    global clicked_points
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}")
        return

    clone = img.copy()
    cv2.namedWindow("Classroom Calibration - Click the 4 corners of the seating area (Top-Left, Top-Right, Bottom-Right, Bottom-Left)")
    cv2.setMouseCallback("Classroom Calibration - Click the 4 corners of the seating area (Top-Left, Top-Right, Bottom-Right, Bottom-Left)", mouse_callback)

    print("--- Calibration Mode ---")
    print("Click the 4 corners of the classroom seating area in this exact order:")
    print("1. Top-Left (Front row, left-most seat)")
    print("2. Top-Right (Front row, right-most seat)")
    print("3. Bottom-Right (Back row, right-most seat)")
    print("4. Bottom-Left (Back row, left-most seat)")
    print("Press 'q' when done.")

    while True:
        temp_img = clone.copy()
        for pt in clicked_points:
            cv2.circle(temp_img, tuple(pt), 5, (0, 255, 0), -1)
        
        cv2.imshow("Classroom Calibration - Click the 4 corners of the seating area (Top-Left, Top-Right, Bottom-Right, Bottom-Left)", temp_img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord("q") or len(clicked_points) == 4:
            break

    cv2.destroyAllWindows()

    if len(clicked_points) == 4:
        # Source points from the image
        src_pts = np.array(clicked_points, dtype="float32")
        
        # Destination points: We project the floor into a perfect 1000x1000 square Bird's Eye View
        # Top-Left, Top-Right, Bottom-Right, Bottom-Left
        dst_pts = np.array([
            [0, 0],
            [1000, 0],
            [1000, 1000],
            [0, 1000]
        ], dtype="float32")

        # Calculate the Homography Matrix
        H, _ = cv2.findHomography(src_pts, dst_pts)
        
        # Load existing config, update H, and save
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        config['homography_matrix'] = H.tolist()
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
            
        print("Calibration Successful! Homography matrix saved to config.")
    else:
        print("Calibration Failed: You must select exactly 4 points.")

# Example usage (Uncomment to run independently)
# calibrate_classroom("sample_classroom.jpg", "../config/classroom_meta.json")