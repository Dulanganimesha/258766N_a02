import numpy as np
import os
import matplotlib.pyplot as plt

def total_least_squares(x, y):
    """Fits a line ax + by + d = 0 using Total Least Squares."""
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    
    # Centering the data
    dx = x - x_mean
    dy = y - y_mean
    
    # Constructing the matrix for SVD
    # We want to minimize the squared perpendicular distances
    M = np.vstack([dx, dy]).T
    _, _, vh = np.linalg.svd(M)
    
    # The last row of vh (or last column of V) is the normal vector (a, b)
    a, b = vh[-1]
    d = -(a * x_mean + b * y_mean)
    
    return a, b, d

def run_ransac(x, y, iterations=100, threshold=0.1):
    """Finds a single line in noisy data using RANSAC."""
    best_inliers_mask = None
    best_params = None
    max_inliers = -1

    for _ in range(iterations):
        # 1. Select 2 random points
        idx = np.random.choice(len(x), 2, replace=False)
        p1 = np.array([x[idx[0]], y[idx[0]]])
        p2 = np.array([x[idx[1]], y[idx[1]]])
        
        # 2. Calculate line parameters (ax + by + d = 0)
        # Vector along the line: p2 - p1. Normal vector: [-(y2-y1), (x2-x1)]
        v = p2 - p1
        if np.linalg.norm(v) == 0: continue
        a, b = -v[1], v[0]
        # Normalize
        norm = np.sqrt(a**2 + b**2)
        a, b = a/norm, b/norm
        d = -(a * p1[0] + b * p1[1])
        
        # 3. Calculate distances of all points to this line
        distances = np.abs(a * x + b * y + d)
        inliers_mask = distances < threshold
        num_inliers = np.sum(inliers_mask)
        
        if num_inliers > max_inliers:
            max_inliers = num_inliers
            best_inliers_mask = inliers_mask
            best_params = (a, b, d)
            
    return best_params, best_inliers_mask

def run_q1(csv_path, output_dir):
    # Load data as specified in the assignment
    D = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    X_cols = D[:, :3]
    Y_cols = D[:, 3:]
    
    # --- Part (a): Total Least Squares on the first line ---
    # According to the prompt, we use data corresponding to the "first line" (x1, y1)
    x1, y1 = X_cols[:, 0], Y_cols[:, 0]
    a_tls, b_tls, d_tls = total_least_squares(x1, y1)
    
    print("--- Part (a) Result ---")
    print(f"TLS Parameters for Line 1: {a_tls:.4f}x + {b_tls:.4f}y + {d_tls:.4f} = 0")
    
    # --- Part (b): RANSAC for three lines ---
    X_all = X_cols.flatten()
    Y_all = Y_cols.flatten()
    
    remaining_x = X_all.copy()
    remaining_y = Y_all.copy()
    
    plt.figure(figsize=(10, 6))
    plt.scatter(X_all, Y_all, c='gray', alpha=0.3, label='All Points')
    
    colors = ['red', 'green', 'blue']
    print("\n--- Part (b) Result (Sequential RANSAC) ---")
    
    for i in range(3):
        params, mask = run_ransac(remaining_x, remaining_y, threshold=0.2)
        a, b, d = params
        
        # Refine the line using TLS on the consensus set (optional but better)
        a, b, d = total_least_squares(remaining_x[mask], remaining_y[mask])
        
        print(f"Line {i+1} parameters: {a:.4f}x + {b:.4f}y + {d:.4f} = 0")
        
        # Plotting the identified line
        line_x = np.array([np.min(X_all), np.max(X_all)])
        line_y = (-a * line_x - d) / b
        plt.plot(line_x, line_y, color=colors[i], linewidth=2, label=f'Line {i+1}')
        plt.scatter(remaining_x[mask], remaining_y[mask], color=colors[i], s=10)
        
        # Mask the consensus: Remove the inliers and continue
        remaining_x = remaining_x[~mask]
        remaining_y = remaining_y[~mask]

    plt.title("Detected Lines using Sequential RANSAC")
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'detected_lines.png'))
    plt.close()
    print(f"Visualization saved to {output_dir}/detected_lines.png")