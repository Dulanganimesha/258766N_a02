import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def run_q2(image_path, output_dir):
    print("\n==============================")
    print("Question 2: Earrings Size")
    print("==============================")

    # Given values
    focal_length_mm = 8
    pixel_size_mm = 2.2 / 1000   # 2.2 micrometers = 0.0022 mm
    distance_mm = 720

    print("\nGiven values:")
    print(f"Focal length, f = {focal_length_mm} mm")
    print(f"Pixel size = {pixel_size_mm} mm/pixel")
    print(f"Distance, Z = {distance_mm} mm")

    # Load image
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    result_img = img.copy()

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur image
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Otsu threshold
    _, thresh = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Invert if background becomes white
    white_pixels = np.sum(thresh == 255)
    black_pixels = np.sum(thresh == 0)

    if white_pixels > black_pixels:
        thresh = cv2.bitwise_not(thresh)

    # Morphological close to join broken parts
    kernel = np.ones((7, 7), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Remove small noise
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Save threshold image for checking
    thresh_path = os.path.join(output_dir, "Question2_threshold.png")
    cv2.imwrite(thresh_path, thresh)

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print(f"\nTotal contours before filtering = {len(contours)}")

    # Filter very small contours
    min_area = 100
    contours = [c for c in contours if cv2.contourArea(c) > min_area]

    print(f"Contours after filtering = {len(contours)}")

    if len(contours) < 2:
        raise Exception(
            "Could not detect two earrings. "
            "Open Output/Question2_threshold.png and check threshold result."
        )

    # Get two largest contours
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]

    # Sort left to right
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])

    results = []

    print("\nFormula:")
    print("Sensor size = pixel count × pixel size")
    print("Real size = (sensor size × distance) / focal length")
    print("Because 0.0022 × 720 / 8 = 0.198 mm per pixel")

    scale_mm_per_pixel = pixel_size_mm * distance_mm / focal_length_mm

    for i, cnt in enumerate(contours, start=1):
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)

        width_pixels = w
        height_pixels = h

        sensor_width_mm = width_pixels * pixel_size_mm
        sensor_height_mm = height_pixels * pixel_size_mm

        real_width_mm = width_pixels * scale_mm_per_pixel
        real_height_mm = height_pixels * scale_mm_per_pixel

        results.append({
            "earring": i,
            "area": area,
            "x": x,
            "y": y,
            "width_pixels": width_pixels,
            "height_pixels": height_pixels,
            "sensor_width_mm": sensor_width_mm,
            "sensor_height_mm": sensor_height_mm,
            "real_width_mm": real_width_mm,
            "real_height_mm": real_height_mm
        })

        # Draw bounding box
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 3)

        cv2.putText(
            result_img,
            f"Earring {i}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            result_img,
            f"{real_width_mm:.1f}mm x {real_height_mm:.1f}mm",
            (x, y + h + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        print(f"\nEarring {i}:")
        print(f"Contour area = {area:.2f}")
        print(f"Bounding box width  = {width_pixels} pixels")
        print(f"Bounding box height = {height_pixels} pixels")

        print("\nStep 1: Convert pixel measurement to sensor size")
        print(f"Sensor width  = {width_pixels} × {pixel_size_mm}")
        print(f"              = {sensor_width_mm:.4f} mm")

        print(f"Sensor height = {height_pixels} × {pixel_size_mm}")
        print(f"              = {sensor_height_mm:.4f} mm")

        print("\nStep 2: Convert sensor size to real-world size")
        print(f"Real width  = ({sensor_width_mm:.4f} × {distance_mm}) / {focal_length_mm}")
        print(f"            = {real_width_mm:.2f} mm")

        print(f"Real height = ({sensor_height_mm:.4f} × {distance_mm}) / {focal_length_mm}")
        print(f"            = {real_height_mm:.2f} mm")

    # Save detected image
    detected_path = os.path.join(output_dir, "Question2_detected_earrings.png")
    cv2.imwrite(detected_path, result_img)

    # Save matplotlib plot
    plt.figure(figsize=(8, 6))
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.title("Question 2: Detected Earrings")
    plt.axis("off")

    plot_path = os.path.join(output_dir, "Question2_plot.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Save text answer
    txt_path = os.path.join(output_dir, "Question2_answers.txt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Question 2 Answers\n")
        f.write("==================\n\n")

        f.write("Given values:\n")
        f.write(f"Focal length, f = {focal_length_mm} mm\n")
        f.write(f"Pixel size = 2.2 micrometers = {pixel_size_mm} mm/pixel\n")
        f.write(f"Distance, Z = {distance_mm} mm\n\n")

        f.write("Formula:\n")
        f.write("Sensor size = pixel count × pixel size\n")
        f.write("Real size = (sensor size × distance) / focal length\n\n")

        f.write("Scale factor:\n")
        f.write("Real size per pixel = pixel size × distance / focal length\n")
        f.write(f"                    = {pixel_size_mm} × {distance_mm} / {focal_length_mm}\n")
        f.write(f"                    = {scale_mm_per_pixel:.3f} mm/pixel\n\n")

        for r in results:
            f.write(f"Earring {r['earring']}:\n")
            f.write(f"Width in pixels = {r['width_pixels']}\n")
            f.write(f"Height in pixels = {r['height_pixels']}\n\n")

            f.write("Sensor size calculation:\n")
            f.write(f"Sensor width = {r['width_pixels']} × {pixel_size_mm}\n")
            f.write(f"             = {r['sensor_width_mm']:.4f} mm\n")
            f.write(f"Sensor height = {r['height_pixels']} × {pixel_size_mm}\n")
            f.write(f"              = {r['sensor_height_mm']:.4f} mm\n\n")

            f.write("Real-world size calculation:\n")
            f.write(f"Real width = ({r['sensor_width_mm']:.4f} × {distance_mm}) / {focal_length_mm}\n")
            f.write(f"           = {r['real_width_mm']:.2f} mm\n")
            f.write(f"Real height = ({r['sensor_height_mm']:.4f} × {distance_mm}) / {focal_length_mm}\n")
            f.write(f"            = {r['real_height_mm']:.2f} mm\n\n")

    print("\nSaved files:")
    print(thresh_path)
    print(detected_path)
    print(plot_path)
    print(txt_path)