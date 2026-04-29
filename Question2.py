import cv2
import numpy as np
import os

def run_q2(image_path, output_dir):
    print(f"Processing Question 2 with image: {image_path}")
    
    # 1. Load the image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not find earrings.jpg")
        return

    # 2. Pre-processing to find the earrings
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Find contours (the earrings)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter for the two largest items (the two earrings)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]

    # 4. Camera Constants
    f = 8.0          # focal length in mm
    v = 720.0        # lens to image plane in mm
    pixel_size = 0.0022  # 2.2um in mm
    
    # Calculate Object Distance (u) and Magnification (M)
    u = 1 / ((1/f) - (1/v))
    M = v / u

    results = []

    for i, cnt in enumerate(contours):
        # Get bounding box in pixels
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Calculate physical dimensions
        real_w = (w * pixel_size) / M
        real_h = (h * pixel_size) / M
        
        results.append((real_w, real_h))
        
        # Draw on image for output
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img, f"{real_w:.2f}x{real_h:.2f}mm", (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 5. Save output
    output_path = os.path.join(output_dir, 'earrings_measured.jpg')
    cv2.imwrite(output_path, img)
    
    print(f"Results for Question 2:")
    for idx, (rw, rh) in enumerate(results):
        print(f" Earring {idx+1}: Width = {rw:.4f} mm, Height = {rh:.4f} mm")