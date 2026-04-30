import os
import numpy as np
import matplotlib.pyplot as plt


def total_least_squares_line(x, y):
    """
    Fits line using Total Least Squares.
    General line form:
        ax + by + c = 0

    Returns:
        a, b, c, slope, intercept
    """

    points = np.column_stack((x, y))

    # Step 1: centroid
    centroid = np.mean(points, axis=0)

    # Step 2: subtract centroid
    centered = points - centroid

    # Step 3: SVD
    U, S, Vt = np.linalg.svd(centered)

    # Step 4: normal vector is last row of Vt
    normal = Vt[-1]
    a, b = normal

    # Step 5: calculate c
    c = -(a * centroid[0] + b * centroid[1])

    # Convert to y = mx + k
    if abs(b) > 1e-12:
        slope = -a / b
        intercept = -c / b
    else:
        slope = np.inf
        intercept = np.nan

    return a, b, c, slope, intercept, centroid, S


def point_line_distance(x, y, a, b, c):
    return np.abs(a * x + b * y + c) / np.sqrt(a**2 + b**2)


def ransac_line(x, y, threshold=0.35, iterations=1000, min_inliers=10):
    best_inliers = None
    best_count = 0

    n = len(x)

    for _ in range(iterations):
        ids = np.random.choice(n, 2, replace=False)

        x1, y1 = x[ids[0]], y[ids[0]]
        x2, y2 = x[ids[1]], y[ids[1]]

        # Avoid same point
        if x1 == x2 and y1 == y2:
            continue

        # Line from two points
        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1

        distances = point_line_distance(x, y, a, b, c)
        inliers = distances < threshold
        count = np.sum(inliers)

        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < min_inliers:
        return None

    # Refit final line using TLS on inliers
    result = total_least_squares_line(x[best_inliers], y[best_inliers])

    return result, best_inliers


def run_q1(csv_path, output_dir):
    print("\n==============================")
    print("Question 1: Line Fitting")
    print("==============================")

    D = np.genfromtxt(csv_path, delimiter=",", skip_header=1)

    X_cols = D[:, :3]
    Y_cols = D[:, 3:]

    x1 = X_cols[:, 0]
    y1 = Y_cols[:, 0]

    # --------------------------------------------------
    # Question 1(a)
    # --------------------------------------------------
    print("\nQuestion 1(a): TLS using first line only")
    print("----------------------------------------")

    a, b, c, m, k, centroid, S = total_least_squares_line(x1, y1)

    print("Step 1: Use only x1 and y1 columns.")
    print(f"Number of points = {len(x1)}")

    print("\nStep 2: Calculate centroid:")
    print(f"x_mean = {centroid[0]:.6f}")
    print(f"y_mean = {centroid[1]:.6f}")

    print("\nStep 3: Subtract centroid from every point.")
    print("Step 4: Apply SVD to centered points.")
    print(f"Singular values = {S}")

    print("\nStep 5: TLS line parameters:")
    print("General line form: ax + by + c = 0")
    print(f"a = {a:.6f}")
    print(f"b = {b:.6f}")
    print(f"c = {c:.6f}")

    print("\nConverted form: y = mx + k")
    print(f"m = {m:.6f}")
    print(f"k = {k:.6f}")
    print(f"Final TLS line: y = {m:.6f}x + {k:.6f}")

    # Plot Q1(a)
    plt.figure(figsize=(8, 6))
    plt.scatter(x1, y1, label="First line points")

    x_range = np.linspace(min(x1), max(x1), 100)
    y_range = m * x_range + k
    plt.plot(x_range, y_range, label="TLS fitted line")

    plt.title("Question 1(a): Total Least Squares Line Fit")
    plt.xlabel("x1")
    plt.ylabel("y1")
    plt.legend()
    plt.grid(True)

    out_path_a = os.path.join(output_dir, "Question1_a_TLS_First_Line.png")
    plt.savefig(out_path_a, dpi=300)
    plt.close()

    print(f"\nSaved plot: {out_path_a}")

    # --------------------------------------------------
    # Question 1(b)
    # --------------------------------------------------
    print("\nQuestion 1(b): RANSAC + TLS for three lines")
    print("-------------------------------------------")

    X_all = X_cols.flatten()
    Y_all = Y_cols.flatten()

    remaining_x = X_all.copy()
    remaining_y = Y_all.copy()

    fitted_lines = []

    for line_no in range(1, 4):
        print(f"\nFinding line {line_no} using RANSAC...")

        ransac_result = ransac_line(
            remaining_x,
            remaining_y,
            threshold=0.35,
            iterations=1500,
            min_inliers=10
        )

        if ransac_result is None:
            print(f"Line {line_no} could not be found.")
            break

        result, inliers = ransac_result
        a, b, c, m, k, centroid, S = result

        fitted_lines.append((a, b, c, m, k, remaining_x[inliers], remaining_y[inliers]))

        print(f"Inliers found = {np.sum(inliers)}")
        print("TLS refinement on RANSAC inliers:")
        print(f"a = {a:.6f}")
        print(f"b = {b:.6f}")
        print(f"c = {c:.6f}")
        print(f"m = {m:.6f}")
        print(f"k = {k:.6f}")
        print(f"Line {line_no}: y = {m:.6f}x + {k:.6f}")

        # Remove inliers before finding next line
        remaining_x = remaining_x[~inliers]
        remaining_y = remaining_y[~inliers]

        print(f"Remaining points after removing line {line_no} = {len(remaining_x)}")

    # Plot Q1(b)
    plt.figure(figsize=(8, 6))
    plt.scatter(X_all, Y_all, label="All points")

    x_min, x_max = min(X_all), max(X_all)
    x_range = np.linspace(x_min, x_max, 200)

    for i, line in enumerate(fitted_lines, start=1):
        a, b, c, m, k, xin, yin = line
        plt.scatter(xin, yin, label=f"Line {i} inliers")
        plt.plot(x_range, m * x_range + k, label=f"Line {i}: y={m:.2f}x+{k:.2f}")

    plt.title("Question 1(b): Three Lines using RANSAC + TLS")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)

    out_path_b = os.path.join(output_dir, "Question1_b_RANSAC_Three_Lines.png")
    plt.savefig(out_path_b, dpi=300)
    plt.close()

    print(f"\nSaved plot: {out_path_b}")

    # Save answers to text file
    txt_path = os.path.join(output_dir, "Question1_answers.txt")

    with open(txt_path, "w") as f:
        f.write("Question 1 Answers\n")
        f.write("==================\n\n")

        f.write("Question 1(a): TLS using first line only\n")
        f.write("----------------------------------------\n")
        f.write("General line form: ax + by + c = 0\n")
        f.write(f"a = {a:.6f}\n")
        f.write(f"b = {b:.6f}\n")
        f.write(f"c = {c:.6f}\n")
        f.write(f"Line form: y = {m:.6f}x + {k:.6f}\n\n")

        f.write("Question 1(b): RANSAC + TLS for three lines\n")
        f.write("-------------------------------------------\n")

        for i, line in enumerate(fitted_lines, start=1):
            a, b, c, m, k, xin, yin = line
            f.write(f"\nLine {i}\n")
            f.write(f"Inliers = {len(xin)}\n")
            f.write(f"a = {a:.6f}\n")
            f.write(f"b = {b:.6f}\n")
            f.write(f"c = {c:.6f}\n")
            f.write(f"Line form: y = {m:.6f}x + {k:.6f}\n")

    print(f"Saved answers: {txt_path}")