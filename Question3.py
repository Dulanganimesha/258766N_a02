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


def save_and_show(title, image, path, cmap=None):
    cv2.imwrite(path, image)

    plt.figure(figsize=(8, 8))

    if cmap == "gray":
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    plt.title(title)
    plt.axis("off")
    plt.show()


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

    height, width = img2.shape[:2]

    # ============================================================
    # Q3(a) Manual corresponding points and homography
    # ============================================================

    print("\n--- Q3(a): Manual Point Selection ---")

    pts1 = select_points(img1, "Image 1: Select points")
    pts2 = select_points(img2, "Image 2: Select corresponding points in same order")

    if len(pts1) != len(pts2):
        raise ValueError("Both images must have the same number of selected points.")

    print("\nManual Points from Image 1:")
    print(pts1)

    print("\nManual Points from Image 2:")
    print(pts2)

    H_manual, mask_manual = cv2.findHomography(pts1, pts2, cv2.RANSAC)

    if H_manual is None:
        raise ValueError("Manual homography failed. Select better points.")

    print("\nManual Homography Matrix:")
    print(H_manual)

    warped_manual = cv2.warpPerspective(img1, H_manual, (width, height))

    manual_warp_path = os.path.join(output_dir, "q3a_manual_warped_image.jpg")
    save_and_show("Q3(a) Manual Warped Image", warped_manual, manual_warp_path)

    # ============================================================
    # Q3(b) Difference image using manual homography
    # ============================================================

    print("\n--- Q3(b): Manual Difference Image ---")

    diff_manual = cv2.absdiff(img2, warped_manual)
    gray_manual = cv2.cvtColor(diff_manual, cv2.COLOR_BGR2GRAY)
    _, thresh_manual = cv2.threshold(gray_manual, 30, 255, cv2.THRESH_BINARY)

    manual_diff_path = os.path.join(output_dir, "q3b_manual_difference_image.jpg")
    manual_thresh_path = os.path.join(output_dir, "q3b_manual_threshold_difference.jpg")

    save_and_show("Q3(b) Manual Difference Image", diff_manual, manual_diff_path)
    save_and_show("Q3(b) Manual Threshold Difference", thresh_manual, manual_thresh_path, cmap="gray")

    # ============================================================
    # Q3(c) ORB keypoints, descriptors and matching
    # ============================================================

    print("\n--- Q3(c): ORB Keypoint Detection and Matching ---")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=3000)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    print("Number of keypoints in image 1:", len(kp1))
    print("Number of keypoints in image 2:", len(kp2))

    if des1 is None or des2 is None:
        raise ValueError("ORB could not find descriptors. Try clearer images.")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    good_matches = matches[:80]

    print("Total matches found:", len(matches))
    print("Good matches used:", len(good_matches))

    match_img = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        good_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    matches_path = os.path.join(output_dir, "q3c_orb_matches.jpg")
    save_and_show("Q3(c) ORB Feature Matches", match_img, matches_path)

    # ============================================================
    # Q3(d) Homography using ORB matches
    # ============================================================

    print("\n--- Q3(d): ORB Homography, Warp and Difference ---")

    if len(good_matches) < 4:
        raise ValueError("Not enough ORB matches to calculate homography.")

    src_pts = np.float32(
        [kp1[m.queryIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    dst_pts = np.float32(
        [kp2[m.trainIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    H_orb, mask_orb = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H_orb is None:
        raise ValueError("ORB homography failed.")

    print("\nORB Homography Matrix:")
    print(H_orb)

    inliers = int(mask_orb.sum())
    print("ORB inlier matches:", inliers)
    print("ORB outlier matches:", len(good_matches) - inliers)

    warped_orb = cv2.warpPerspective(img1, H_orb, (width, height))

    diff_orb = cv2.absdiff(img2, warped_orb)
    gray_orb = cv2.cvtColor(diff_orb, cv2.COLOR_BGR2GRAY)
    _, thresh_orb = cv2.threshold(gray_orb, 30, 255, cv2.THRESH_BINARY)

    orb_warp_path = os.path.join(output_dir, "q3d_orb_warped_image.jpg")
    orb_diff_path = os.path.join(output_dir, "q3d_orb_difference_image.jpg")
    orb_thresh_path = os.path.join(output_dir, "q3d_orb_threshold_difference.jpg")

    save_and_show("Q3(d) ORB Warped Image", warped_orb, orb_warp_path)
    save_and_show("Q3(d) ORB Difference Image", diff_orb, orb_diff_path)
    save_and_show("Q3(d) ORB Threshold Difference", thresh_orb, orb_thresh_path, cmap="gray")

    print("\nQuestion 3 completed successfully.")
    print("Saved outputs:")
    print(manual_warp_path)
    print(manual_diff_path)
    print(manual_thresh_path)
    print(matches_path)
    print(orb_warp_path)
    print(orb_diff_path)
    print(orb_thresh_path)