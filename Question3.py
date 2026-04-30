import cv2
import numpy as np
import os
import matplotlib.pyplot as plt


def select_points(image, title):
    points = []
    done = [False]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title + "\nClick at least 6 points, then press ENTER")
    ax.axis("on")

    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            x, y = int(event.xdata), int(event.ydata)

            points.append([x, y])

            ax.plot(x, y, 'ro')
            ax.text(x + 10, y + 10, str(len(points)),
                    color='yellow', fontsize=12, fontweight='bold')

            print(f"Point {len(points)} selected: ({x}, {y})")
            fig.canvas.draw()

    def onkey(event):
        if event.key == 'enter':
            if len(points) < 6:
                print("Please select at least 6 points before pressing ENTER.")
            else:
                done[0] = True
                plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', onclick)
    fig.canvas.mpl_connect('key_press_event', onkey)

    while not done[0]:
        plt.pause(0.1)

    return np.array(points, dtype=np.float32)


def run_q3(img1_path, img2_path, output_dir):
    print("\nRunning Question 3: Homography and Image Difference")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None:
        raise FileNotFoundError(f"Could not read image 1: {img1_path}")

    if img2 is None:
        raise FileNotFoundError(f"Could not read image 2: {img2_path}")

    # Select matching points
    pts1 = select_points(img1, "Image 1: Select points")
    pts2 = select_points(img2, "Image 2: Select corresponding points in same order")

    if len(pts1) != len(pts2):
        raise ValueError("Both images must have the same number of selected points.")

    print("\nImage 1 Points:")
    print(pts1)

    print("\nImage 2 Points:")
    print(pts2)

    # Calculate homography
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC)

    if H is None:
        raise ValueError("Homography calculation failed. Select better matching points.")

    print("\nHomography Matrix H:")
    print(H)

    # Warp image 1 into image 2 perspective
    height, width = img2.shape[:2]
    warped_img = cv2.warpPerspective(img1, H, (width, height))

    # Difference calculation
    diff_img = cv2.absdiff(img2, warped_img)

    # Convert difference to grayscale
    gray_diff = cv2.cvtColor(diff_img, cv2.COLOR_BGR2GRAY)

    # Threshold difference image
    _, threshold_diff = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)

    # Save outputs
    warped_path = os.path.join(output_dir, "q3_warped_image.jpg")
    diff_path = os.path.join(output_dir, "q3_difference_image.jpg")
    threshold_path = os.path.join(output_dir, "q3_threshold_difference.jpg")

    cv2.imwrite(warped_path, warped_img)
    cv2.imwrite(diff_path, diff_img)
    cv2.imwrite(threshold_path, threshold_diff)

    print("\nQuestion 3 completed successfully.")
    print("Warped Image Saved      :", warped_path)
    print("Difference Image Saved  :", diff_path)
    print("Threshold Image Saved   :", threshold_path)

    # Display results
    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB))
    plt.title("Warped Image")
    plt.axis("off")
    plt.show()

    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(diff_img, cv2.COLOR_BGR2RGB))
    plt.title("Difference Image")
    plt.axis("off")
    plt.show()

    plt.figure(figsize=(8, 8))
    plt.imshow(threshold_diff, cmap="gray")
    plt.title("Thresholded Difference Image")
    plt.axis("off")
    plt.show()