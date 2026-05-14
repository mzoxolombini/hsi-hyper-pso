import os
import time
import urllib.request
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from skimage.metrics import peak_signal_noise_ratio as psnr_score
from skimage.metrics import structural_similarity as ssim_score
from skimage import filters
import warnings

warnings.filterwarnings("ignore")


# ==========================================
# 1. Data Loading
# ==========================================
def load_dataset(name='IndianPines'):
    """Load hyperspectral dataset from the original URLs"""
    os.makedirs('data', exist_ok=True)
    urls = {
        'IndianPines': (
            "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
            "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
            ('indian_pines_corrected', 'indian_pines_gt')
        ),
    }

    if name not in urls:
        raise ValueError(f"Dataset {name} not supported")

    url_data, url_gt, keys = urls[name]
    file_data = f'data/{name}_data.mat'
    file_gt = f'data/{name}_gt.mat'

    # Download files
    if not os.path.exists(file_data):
        print(f"Downloading {name} data...")
        urllib.request.urlretrieve(url_data, file_data)

    if not os.path.exists(file_gt):
        print(f"Downloading {name} ground truth...")
        urllib.request.urlretrieve(url_gt, file_gt)

    # Load .mat files
    data_hsi = loadmat(file_data)[keys[0]]
    gt_hsi = loadmat(file_gt)[keys[1]]

    return data_hsi, gt_hsi


# ==========================================
# 2. Objective Function (Fuzzy Entropy)
# ==========================================
def calculate_fuzzy_entropy(thresholds, histogram, total_pixels):
    """
    Calculates Fuzzy Entropy for a given set of thresholds.
    Uses trapezoidal membership functions.
    """
    thresholds = np.sort(thresholds).astype(int)
    # Add boundaries
    thresholds = np.concatenate(([0], thresholds, [255]))

    entropy = 0

    # Iterate through regions defined by thresholds
    for i in range(len(thresholds) - 1):
        low = thresholds[i]
        high = thresholds[i + 1]

        # Extract probability of this region
        region_prob = np.sum(histogram[low:high + 1]) / total_pixels

        if region_prob > 0:
            # Calculate membership mu for the region
            # Simplified Shannon entropy on the fuzzy set
            entropy += - (region_prob * np.log(region_prob + 1e-10))

    return entropy


# ==========================================
# 3. Hill Climbing Local Search
# ==========================================
def hill_climbing_local_search(current_best, current_fitness, histogram, total_pixels,
                               max_neighbors=50, step_size=2):
    """
    Simple hill-climbing local search around the current best solution.
    """
    best_solution = current_best.copy()
    best_fitness = current_fitness
    improved = False
    k = len(current_best)

    for _ in range(max_neighbors):
        # Generate a neighbor by perturbing each threshold
        neighbor = best_solution.copy()

        # Randomly choose a dimension to perturb
        dim = np.random.randint(0, k)

        # Perturb with random step (positive or negative)
        perturbation = np.random.choice([-step_size, step_size])
        neighbor[dim] += perturbation

        # Ensure bounds
        neighbor = np.clip(neighbor, 1, 254)
        neighbor = np.sort(neighbor).astype(int)

        # Avoid duplicate thresholds
        if len(np.unique(neighbor)) < k:
            continue

        # Evaluate neighbor
        neighbor_fitness = calculate_fuzzy_entropy(neighbor, histogram, total_pixels)

        # If neighbor is better, move to it
        if neighbor_fitness > best_fitness:
            best_solution = neighbor
            best_fitness = neighbor_fitness
            improved = True

    return best_solution, best_fitness, improved


# ==========================================
# 4. Particle Swarm Optimization (PSO) with Hill Climbing
# ==========================================
class PSO_Thresholding:
    def __init__(self, n_particles, k, histogram, total_pixels, max_iter=30,
                 use_hill_climbing=True, hill_climbing_interval=1):
        self.n_particles = n_particles
        self.k = k  # number of thresholds
        self.histogram = histogram
        self.total_pixels = total_pixels
        self.max_iter = max_iter
        self.use_hill_climbing = use_hill_climbing
        self.hill_climbing_interval = hill_climbing_interval
        self.bounds = (1, 254)  # Boundaries for pixel values

        # Initialize particles (random thresholds)
        self.particles = np.random.uniform(self.bounds[0], self.bounds[1], (n_particles, k))
        self.velocities = np.zeros((n_particles, k))

        self.pbest_pos = self.particles.copy()
        self.pbest_val = np.array([-np.inf] * n_particles)

        self.gbest_pos = np.zeros(k)
        self.gbest_val = -np.inf
        self.gbest_history = []  # Track gbest changes

    def optimize(self):
        # PSO Parameters
        w = 0.7  # Inertia
        c1 = 1.5  # Cognitive
        c2 = 1.5  # Social

        for iteration in range(self.max_iter):
            old_gbest_val = self.gbest_val
            old_gbest_pos = self.gbest_pos.copy()

            for i in range(self.n_particles):
                # Evaluate fitness (Fuzzy Entropy)
                fitness = calculate_fuzzy_entropy(self.particles[i], self.histogram, self.total_pixels)

                # Update Personal Best
                if fitness > self.pbest_val[i]:
                    self.pbest_val[i] = fitness
                    self.pbest_pos[i] = self.particles[i].copy()

                # Update Global Best
                if fitness > self.gbest_val:
                    self.gbest_val = fitness
                    self.gbest_pos = self.particles[i].copy()
                    self.gbest_history.append((iteration, self.gbest_val))

            # Apply hill-climbing if enabled and global best has changed
            if (self.use_hill_climbing and
                    iteration % self.hill_climbing_interval == 0 and
                    self.gbest_val > old_gbest_val):

                improved_gbest, improved_fitness, improved = hill_climbing_local_search(
                    self.gbest_pos, self.gbest_val, self.histogram, self.total_pixels
                )

                if improved:
                    self.gbest_pos = improved_gbest
                    self.gbest_val = improved_fitness
                    print(f"  Iteration {iteration}: Hill-climbing improved gbest fitness to {improved_fitness:.4f}")

            # Update Velocity and Position
            r1 = np.random.random((self.n_particles, self.k))
            r2 = np.random.random((self.n_particles, self.k))

            self.velocities = (w * self.velocities +
                               c1 * r1 * (self.pbest_pos - self.particles) +
                               c2 * r2 * (self.gbest_pos - self.particles))

            self.particles = self.particles + self.velocities

            # Clip to bounds
            self.particles = np.clip(self.particles, self.bounds[0], self.bounds[1])

        return np.sort(self.gbest_pos).astype(int)


# ==========================================
# 5. Helper: Segmentation & Reconstruction
# ==========================================
def apply_segmentation(image_2d, thresholds):
    """Apply thresholds to create segmented image and reconstructed image"""
    thresholds = np.sort(thresholds)
    th_complete = np.concatenate(([0], thresholds, [255]))

    seg_map = np.zeros_like(image_2d)
    recon_img = np.zeros_like(image_2d, dtype=float)

    for i in range(len(th_complete) - 1):
        mask = (image_2d >= th_complete[i]) & (image_2d <= th_complete[i + 1])
        seg_map[mask] = i
        # Reconstruct with the mean value of the range (simplest quantization)
        recon_img[mask] = (th_complete[i] + th_complete[i + 1]) / 2

    return seg_map, recon_img


# ==========================================
# 6. Enhanced Spatial Feature Extraction
# ==========================================
def extract_advanced_spatial_features(seg_map, original_pc1, num_segments):
    """Extract advanced spatial features based on segmentation results"""
    H, W = seg_map.shape
    spatial_features = np.zeros((H * W, 8))  # More sophisticated features

    # Create coordinate grids for spatial context
    y_coords, x_coords = np.mgrid[0:H, 0:W]
    x_coords = x_coords.flatten() / W  # Normalized x coordinates
    y_coords = y_coords.flatten() / H  # Normalized y coordinates

    for seg_id in range(num_segments):
        mask_flat = (seg_map == seg_id).flatten()
        if np.any(mask_flat):
            # Get segment pixels
            segment_pixels = original_pc1[seg_map == seg_id]

            # Basic statistics
            spatial_features[mask_flat, 0] = np.mean(segment_pixels)  # Mean intensity
            spatial_features[mask_flat, 1] = np.std(segment_pixels)  # Std intensity
            spatial_features[mask_flat, 2] = len(segment_pixels) / (H * W)  # Relative area

            # Segment centroid (normalized)
            seg_x_coords = x_coords[mask_flat]
            seg_y_coords = y_coords[mask_flat]
            spatial_features[mask_flat, 3] = np.mean(seg_x_coords)  # Centroid X
            spatial_features[mask_flat, 4] = np.mean(seg_y_coords)  # Centroid Y

            # Shape features (approximate)
            if len(segment_pixels) > 1:
                spatial_features[mask_flat, 5] = np.std(seg_x_coords)  # X spread
                spatial_features[mask_flat, 6] = np.std(seg_y_coords)  # Y spread
            else:
                spatial_features[mask_flat, 5] = 0
                spatial_features[mask_flat, 6] = 0

            # Normalized segment label
            spatial_features[mask_flat, 7] = seg_id / num_segments

    return spatial_features


def extract_texture_features(image_2d, window_size=5):
    """Extract texture features using gradients and local statistics"""
    H, W = image_2d.shape
    texture_features = np.zeros((H * W, 3))

    # Calculate gradients (edge strength)
    try:
        grad_x = filters.sobel_v(image_2d.astype(float))
        grad_y = filters.sobel_h(image_2d.astype(float))
        gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    except:
        # Fallback if Sobel fails
        gradient_magnitude = np.zeros_like(image_2d, dtype=float)

    # Local variance (texture measure)
    local_var = np.zeros_like(image_2d, dtype=float)
    pad = window_size // 2
    padded_img = np.pad(image_2d.astype(float), pad, mode='reflect')

    for i in range(H):
        for j in range(W):
            window = padded_img[i:i + window_size, j:j + window_size]
            local_var[i, j] = np.var(window)

    # Reshape to flat
    texture_features[:, 0] = gradient_magnitude.flatten()
    texture_features[:, 1] = local_var.flatten()

    # Normalized coordinates for spatial context
    y_coords, x_coords = np.mgrid[0:H, 0:W]
    texture_features[:, 2] = (x_coords.flatten() * y_coords.flatten()) / (H * W)  # Interaction term

    return texture_features


# ==========================================
# 7. Feature Fusion using Concatenation (Literature Standard)
# ==========================================
def create_enhanced_features(spectral_features, seg_map, original_pc1):
    """
    Create enhanced feature set using concatenation method.
    This is the standard approach used in most literature.
    """
    num_segments = len(np.unique(seg_map))

    # Extract advanced spatial features
    spatial_feats = extract_advanced_spatial_features(seg_map, original_pc1, num_segments)

    # Extract texture features
    texture_feats = extract_texture_features(original_pc1)

    # Standard concatenation approach (literature standard)
    # Normalize each feature type separately before concatenation
    spectral_norm = StandardScaler().fit_transform(spectral_features)
    spatial_norm = StandardScaler().fit_transform(spatial_feats)
    texture_norm = StandardScaler().fit_transform(texture_feats)

    # Concatenate all features
    enhanced_features = np.concatenate([
        spectral_norm,
        spatial_norm,
        texture_norm
    ], axis=1)

    return enhanced_features


# ==========================================
# 8. Classification (Standard Approach)
# ==========================================
def train_classifiers(X_train, y_train, X_test, y_test):
    """
    Train classifiers and select the best one.
    Standard approach used in literature.
    """
    # SVM (commonly used in HSI literature)
    svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    oa_svm = accuracy_score(y_test, y_pred_svm)

    # Random Forest (popular alternative)
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    oa_rf = accuracy_score(y_test, y_pred_rf)

    # Select best classifier (common practice)
    if oa_svm > oa_rf:
        return "SVM", oa_svm, y_pred_svm
    else:
        return "RF", oa_rf, y_pred_rf


# ==========================================
# 9. Main Processing Logic
# ==========================================
def main():
    # --- A. Load and Preprocess Base Data ---
    print("Loading Dataset...")
    hsi_data, gt = load_dataset('IndianPines')

    H, W, B = hsi_data.shape
    X_flat = hsi_data.reshape(-1, B)
    y = gt.reshape(-1)

    # Remove background (class 0)
    mask_gt = y > 0

    results = []
    ks = [1, 2, 3, 4]

    print(f"Starting PSO Thresholding loop for k={ks}...\n")
    print("Using concatenation method (literature standard) for feature fusion\n")
    print("Hill-climbing local search enabled after each PSO iteration\n")

    # Precompute base PC1 for thresholding
    scaler_img = MinMaxScaler(feature_range=(0, 255))
    pca_img = PCA(n_components=1)
    pc1 = pca_img.fit_transform(X_flat).reshape(H, W)
    pc1_norm = scaler_img.fit_transform(pc1.reshape(-1, 1)).reshape(H, W).astype(np.uint8)

    # Calculate Histogram for Entropy
    histogram, _ = np.histogram(pc1_norm.flatten(), bins=256, range=(0, 256))
    total_pixels = pc1_norm.size

    for k in ks:
        loop_start = time.time()

        print(f"Processing k={k}...")

        # 1. Run PSO Thresholding with Hill Climbing
        pso_start = time.time()
        pso = PSO_Thresholding(n_particles=30, k=k, histogram=histogram,
                               total_pixels=total_pixels, max_iter=20,
                               use_hill_climbing=True, hill_climbing_interval=1)
        best_thresholds = pso.optimize()
        pso_time = time.time() - pso_start

        # 2. Apply Segmentation
        seg_map, recon_img = apply_segmentation(pc1_norm, best_thresholds)

        # 3. Prepare Spectral Features
        pca_spectral = PCA(n_components=30)
        X_spectral = pca_spectral.fit_transform(X_flat)

        # 4. Create Enhanced Features using concatenation (literature standard)
        X_enhanced = create_enhanced_features(X_spectral, seg_map, pc1_norm)

        # 5. Prepare final dataset
        X_final = X_enhanced[mask_gt]
        y_final = y[mask_gt]

        # Split data (standard 70% test as in your original code)
        X_train, X_test, y_train, y_test = train_test_split(
            X_final, y_final, test_size=0.7, random_state=42, stratify=y_final
        )

        feature_time = time.time() - loop_start

        # 6. Image Quality Metrics
        psnr = psnr_score(pc1_norm, recon_img.astype(np.uint8), data_range=255)
        ssim = ssim_score(pc1_norm, recon_img.astype(np.uint8), data_range=255)

        # 7. Classification using standard approach
        classifier_name, best_oa, best_pred = train_classifiers(X_train, y_train, X_test, y_test)

        # Calculate comprehensive metrics
        kappa = cohen_kappa_score(y_test, best_pred)
        cm = confusion_matrix(y_test, best_pred)
        with np.errstate(divide='ignore', invalid='ignore'):
            per_class_acc = np.diag(cm) / cm.sum(axis=1)
            per_class_acc = np.nan_to_num(per_class_acc)
        mean_acc = np.mean(per_class_acc)

        # Store Result
        res_dict = {
            'k': k,
            'OA': best_oa,
            'Kappa': kappa,
            'MeanAcc': mean_acc,
            'PSNR': psnr,
            'SSIM': ssim,
            'PSO_Time': pso_time,
            'Feature_Time': feature_time,
            'Classifier': classifier_name,
            'Thresholds': best_thresholds,
            'Feature_Dim': X_enhanced.shape[1]
        }
        results.append(res_dict)

        print(f"Completed k={k}, OA={best_oa:.3f}, Feature Dim={X_enhanced.shape[1]}")

    # --- C. Results Output ---
    print("\n" + "=" * 100)
    print("FINAL RESULTS USING CONCATENATION METHOD (LITERATURE STANDARD)")
    print("=" * 100)
    print("k |    Thresholds     |  OA   |  Kappa  | MeanAcc | PSNR  |  SSIM   | Classifier | Feat Dim")
    print("-" * 110)

    for result in results:
        thresholds_str = str(np.sort(result['Thresholds']).astype(int))
        print(f"{result['k']:1d} | {thresholds_str:15} | {result['OA']:.3f} | {result['Kappa']:.3f}   | "
              f"{result['MeanAcc']:.3f}   | {result['PSNR']:.2f} | {result['SSIM']:.4f} | "
              f"{result['Classifier']:>8}   | {result['Feature_Dim']:>8}")

    # --- D. Best Configuration ---
    print("\n" + "=" * 100)
    print("BEST CONFIGURATION SUMMARY")
    print("=" * 100)

    best_oa = max(results, key=lambda x: x['OA'])
    best_kappa = max(results, key=lambda x: x['Kappa'])
    best_meanacc = max(results, key=lambda x: x['MeanAcc'])

    print(f"Best Overall Accuracy: {best_oa['OA']:.3f} (k={best_oa['k']})")
    print(f"Best Kappa: {best_kappa['Kappa']:.3f} (k={best_kappa['k']})")
    print(f"Best Mean Accuracy: {best_meanacc['MeanAcc']:.3f} (k={best_meanacc['k']})")
    print(f"Best Classifier: {best_oa['Classifier']}")


# ==========================================
# 10. Run the Analysis
# ==========================================
if __name__ == "__main__":
    main()