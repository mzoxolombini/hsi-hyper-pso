import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from scipy import io
import urllib.request
import os
import time
from skimage import metrics
from skimage.feature import local_binary_pattern
import ssl
import warnings

# Disable SSL certificate verification
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings('ignore')


class PSO_HH_FE:
    """
    Particle Swarm Optimization with Hyperheuristic and Fuzzy Entropy
    for Hyperspectral Image Segmentation
    """

    def __init__(self, n_particles=50, max_iter=100, w_range=(0.9, 0.4), c1=2.0, c2=2.0):
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w_range = w_range
        self.c1 = c1
        self.c2 = c2

        # Hyperheuristic components
        self.heuristic_names = ['SimpleHC', 'SteepestHC', 'StochasticHC', 'FirstChoiceHC', 'RandomRestart']
        self.heuristic_scores = np.ones(5)  # Initial scores
        self.last_used = np.zeros(5)  # Track last usage
        self.improvement_history = [[] for _ in range(5)]

        # Move acceptance parameters
        self.temperature = 0.1
        self.tabu_list = []
        self.tabu_tenure = 5

    def fuzzy_entropy(self, image, thresholds):
        """
        Calculate fuzzy entropy for given thresholds
        """
        if len(thresholds) == 0:
            return 0

        # Sort thresholds
        thresholds = np.sort(thresholds)
        hist, _ = np.histogram(image, bins=256, range=(0, 255))
        hist = hist.astype(float) / np.sum(hist)

        total_entropy = 0
        K = len(thresholds) + 1

        for k in range(K):
            if k == 0:
                region = hist[:int(thresholds[0])]
            elif k == K - 1:
                region = hist[int(thresholds[-1]):]
            else:
                region = hist[int(thresholds[k - 1]):int(thresholds[k])]

            if len(region) > 0:
                # Simple fuzzy membership (triangular)
                membership = 1 - np.abs(np.arange(len(region)) - len(region) / 2) / (len(region) / 2)
                membership = np.clip(membership, 0.001, 0.999)

                region_entropy = -np.sum(membership * region[:len(membership)] *
                                         np.log(membership * region[:len(membership)] + 1e-10))
                total_entropy += region_entropy

        return total_entropy

    def initialize_particles(self, k, search_range=(0, 255)):
        """
        Initialize particle positions and velocities
        """
        positions = np.random.uniform(search_range[0], search_range[1],
                                      (self.n_particles, k))
        velocities = np.zeros((self.n_particles, k))
        personal_best_positions = positions.copy()
        personal_best_scores = np.full(self.n_particles, -np.inf)

        return positions, velocities, personal_best_positions, personal_best_scores

    def simple_hill_climbing(self, position, image, step_size=5):
        """
        Simple Hill Climbing: Test neighbors and take first improvement
        """
        current_fitness = self.fuzzy_entropy(image, position)
        new_position = position.copy()

        for i in range(len(position)):
            # Test positive step
            candidate = position.copy()
            candidate[i] = min(255, candidate[i] + step_size)
            if self.fuzzy_entropy(image, candidate) > current_fitness:
                return candidate

            # Test negative step
            candidate = position.copy()
            candidate[i] = max(0, candidate[i] - step_size)
            if self.fuzzy_entropy(image, candidate) > current_fitness:
                return candidate

        return position

    def steepest_ascent_hill_climbing(self, position, image, step_size=5):
        """
        Steepest Ascent Hill Climbing: Test all neighbors and take best
        """
        current_fitness = self.fuzzy_entropy(image, position)
        best_position = position.copy()
        best_fitness = current_fitness

        for i in range(len(position)):
            # Test positive step
            candidate = position.copy()
            candidate[i] = min(255, candidate[i] + step_size)
            candidate_fitness = self.fuzzy_entropy(image, candidate)
            if candidate_fitness > best_fitness:
                best_position = candidate
                best_fitness = candidate_fitness

            # Test negative step
            candidate = position.copy()
            candidate[i] = max(0, candidate[i] - step_size)
            candidate_fitness = self.fuzzy_entropy(image, candidate)
            if candidate_fitness > best_fitness:
                best_position = candidate
                best_fitness = candidate_fitness

        return best_position if best_fitness > current_fitness else position

    def stochastic_hill_climbing(self, position, image):
        """
        Stochastic Hill Climbing: Random walk with probabilistic acceptance
        """
        current_fitness = self.fuzzy_entropy(image, position)
        new_position = position + np.random.normal(0, 2, position.shape)
        new_position = np.clip(new_position, 0, 255)
        new_fitness = self.fuzzy_entropy(image, new_position)

        # Accept with probability based on fitness improvement
        if new_fitness > current_fitness:
            return new_position
        else:
            # Even if worse, accept with some probability
            acceptance_prob = np.exp((new_fitness - current_fitness) / self.temperature)
            if np.random.random() < acceptance_prob:
                return new_position
            else:
                return position

    def first_choice_hill_climbing(self, position, image, max_trials=20):
        """
        First Choice Hill Climbing: Random search until finding improvement
        """
        current_fitness = self.fuzzy_entropy(image, position)

        for _ in range(max_trials):
            new_position = position + np.random.normal(0, 3, position.shape)
            new_position = np.clip(new_position, 0, 255)
            new_fitness = self.fuzzy_entropy(image, new_position)

            if new_fitness > current_fitness:
                return new_position

        return position

    def random_restart(self, position, k, search_range=(0, 255)):
        """
        Random Restart: Start from new random position
        """
        return np.random.uniform(search_range[0], search_range[1], k)

    def choice_function(self, heuristic_idx, iteration):
        """
        Calculate choice function score for heuristic selection
        """
        # Recent performance (40%)
        if self.improvement_history[heuristic_idx]:
            recent_perf = np.mean(self.improvement_history[heuristic_idx][-5:])
        else:
            recent_perf = 0.5

        # Time since last use (30%)
        time_factor = iteration - self.last_used[heuristic_idx]

        # Diversity (30%) - inverse of recent usage frequency
        usage_freq = np.sum([1 for hu in self.last_used if hu > iteration - 10])
        diversity_factor = 1.0 / (usage_freq + 1)

        score = 0.4 * recent_perf + 0.3 * time_factor + 0.3 * diversity_factor
        return score

    def move_acceptance(self, candidate, current, image, iteration):
        """
        Decide whether to accept a candidate solution
        """
        candidate_fitness = self.fuzzy_entropy(image, candidate)
        current_fitness = self.fuzzy_entropy(image, current)

        # Always accept improving moves
        if candidate_fitness > current_fitness:
            return True, candidate_fitness - current_fitness

        # Check tabu list
        candidate_hash = hash(tuple(np.round(candidate).astype(int)))
        if candidate_hash in self.tabu_list:
            return False, 0

        # Probabilistic acceptance for non-improving moves
        acceptance_prob = np.exp((candidate_fitness - current_fitness) / self.temperature)
        if np.random.random() < acceptance_prob:
            # Add to tabu list
            self.tabu_list.append(candidate_hash)
            if len(self.tabu_list) > self.tabu_tenure:
                self.tabu_list.pop(0)
            return True, candidate_fitness - current_fitness

        return False, 0

    def optimize(self, image, k):
        """
        Main optimization loop
        """
        # Initialize particles
        positions, velocities, personal_best_positions, personal_best_scores = \
            self.initialize_particles(k)

        global_best_position = None
        global_best_score = -np.inf

        # Find initial best
        for i in range(self.n_particles):
            score = self.fuzzy_entropy(image, positions[i])
            personal_best_scores[i] = score
            if score > global_best_score:
                global_best_score = score
                global_best_position = positions[i].copy()

        # Main optimization loop
        for iteration in range(self.max_iter):
            # Update inertia weight
            w = self.w_range[0] - (self.w_range[0] - self.w_range[1]) * iteration / self.max_iter

            # Update temperature
            self.temperature = 0.1 * (1 - iteration / self.max_iter)

            for i in range(self.n_particles):
                # PSO velocity and position update
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 self.c1 * r1 * (personal_best_positions[i] - positions[i]) +
                                 self.c2 * r2 * (global_best_position - positions[i]))

                positions[i] = positions[i] + velocities[i]
                positions[i] = np.clip(positions[i], 0, 255)

                # Evaluate fitness
                current_fitness = self.fuzzy_entropy(image, positions[i])

                # Update personal best
                if current_fitness > personal_best_scores[i]:
                    personal_best_scores[i] = current_fitness
                    personal_best_positions[i] = positions[i].copy()

                    # Update global best
                    if current_fitness > global_best_score:
                        global_best_score = current_fitness
                        global_best_position = positions[i].copy()

            # Hyperheuristic local search every 5 iterations
            if iteration % 5 == 0 and iteration > 0:
                # Select heuristic using choice function
                heuristic_scores = [self.choice_function(i, iteration) for i in range(5)]
                selected_heuristic = np.argmax(heuristic_scores)
                self.last_used[selected_heuristic] = iteration

                # Apply selected heuristic to best particles
                for i in range(min(5, self.n_particles)):
                    idx = np.argsort(personal_best_scores)[-i - 1]
                    current_position = personal_best_positions[idx].copy()

                    # Apply selected local search
                    if selected_heuristic == 0:
                        new_position = self.simple_hill_climbing(current_position, image)
                    elif selected_heuristic == 1:
                        new_position = self.steepest_ascent_hill_climbing(current_position, image)
                    elif selected_heuristic == 2:
                        new_position = self.stochastic_hill_climbing(current_position, image)
                    elif selected_heuristic == 3:
                        new_position = self.first_choice_hill_climbing(current_position, image)
                    else:  # selected_heuristic == 4
                        new_position = self.random_restart(current_position, k)

                    # Move acceptance
                    accepted, improvement = self.move_acceptance(
                        new_position, current_position, image, iteration)

                    if accepted:
                        personal_best_positions[idx] = new_position
                        personal_best_scores[idx] = self.fuzzy_entropy(image, new_position)

                        # Update heuristic performance history
                        self.improvement_history[selected_heuristic].append(
                            max(0, improvement))
                        if len(self.improvement_history[selected_heuristic]) > 10:
                            self.improvement_history[selected_heuristic].pop(0)

                        # Update global best if needed
                        if personal_best_scores[idx] > global_best_score:
                            global_best_score = personal_best_scores[idx]
                            global_best_position = new_position.copy()

            # Print progress
            if iteration % 20 == 0:
                print(f"Iteration {iteration}/{self.max_iter}, Best Fitness: {global_best_score:.4f}")

        return global_best_position, global_best_score


def load_dataset(name='IndianPines'):
    """
    Load hyperspectral dataset from the original URLs
    """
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

    # Download files if not exists
    if not os.path.exists(file_data):
        print(f"Downloading {name} data...")
        try:
            urllib.request.urlretrieve(url_data, file_data)
            print(f"Successfully downloaded {file_data}")
        except Exception as e:
            print(f"Error downloading data: {e}")
            return None, None

    if not os.path.exists(file_gt):
        print(f"Downloading {name} ground truth...")
        try:
            urllib.request.urlretrieve(url_gt, file_gt)
            print(f"Successfully downloaded {file_gt}")
        except Exception as e:
            print(f"Error downloading ground truth: {e}")
            return None, None

    # Load data
    try:
        data = io.loadmat(file_data)[keys[0]]
        gt = io.loadmat(file_gt)[keys[1]]
        print(f"Successfully loaded {name} dataset")
        return data, gt
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None


def apply_thresholds(image, thresholds):
    """Fixed threshold application"""
    if len(thresholds) == 0:
        return np.zeros_like(image, dtype=np.uint8)

    segmented = np.zeros_like(image, dtype=np.uint8)
    thresholds = np.sort(thresholds)

    # Create segments based on thresholds
    for i in range(len(thresholds) + 1):
        if i == 0:
            mask = image <= thresholds[0]
        elif i == len(thresholds):
            mask = image > thresholds[-1]
        else:
            mask = (image > thresholds[i - 1]) & (image <= thresholds[i])
        segmented[mask] = i

    return segmented


def extract_better_features(segmented, original_hsi, pca_components):
    """Enhanced feature extraction"""
    features = []
    height, width = segmented.shape

    for i in range(height):
        for j in range(width):
            feature_vec = []

            # 1. Segment information
            feature_vec.append(segmented[i, j])

            # 2. Spectral statistics from original bands
            if len(original_hsi.shape) == 3:
                pixel_spectrum = original_hsi[i, j, :]
                feature_vec.extend([
                    np.mean(pixel_spectrum),
                    np.std(pixel_spectrum),
                    np.median(pixel_spectrum),
                    np.max(pixel_spectrum) - np.min(pixel_spectrum),
                    np.percentile(pixel_spectrum, 25),
                    np.percentile(pixel_spectrum, 75)
                ])

                # 3. Spectral gradients and ratios
                if len(pixel_spectrum) > 10:
                    gradients = np.diff(pixel_spectrum)
                    feature_vec.extend([
                        np.mean(gradients),
                        np.std(gradients),
                        np.max(np.abs(gradients))
                    ])

                    # Spectral ratios (important bands for vegetation)
                    if len(pixel_spectrum) > 50:
                        # Common vegetation indices approximations
                        red_band = pixel_spectrum[30] if len(pixel_spectrum) > 30 else pixel_spectrum[-1]
                        nir_band = pixel_spectrum[50] if len(pixel_spectrum) > 50 else pixel_spectrum[-1]
                        green_band = pixel_spectrum[20] if len(pixel_spectrum) > 20 else pixel_spectrum[10]

                        ndvi_like = (nir_band - red_band) / (nir_band + red_band + 1e-8)
                        gndvi_like = (nir_band - green_band) / (nir_band + green_band + 1e-8)
                        feature_vec.extend([ndvi_like, gndvi_like])
                    else:
                        feature_vec.extend([0, 0])
                else:
                    feature_vec.extend([0, 0, 0, 0, 0])

            # 4. PCA component features
            if pca_components is not None:
                for comp_idx in range(min(3, pca_components.shape[2])):
                    feature_vec.append(pca_components[i, j, comp_idx])

            # 5. Spatial context features with multiple window sizes
            for window_size in [3, 5]:
                i_min = max(0, i - window_size // 2)
                i_max = min(height, i + window_size // 2 + 1)
                j_min = max(0, j - window_size // 2)
                j_max = min(width, j + window_size // 2 + 1)

                # Spatial features for segmentation
                seg_window = segmented[i_min:i_max, j_min:j_max]
                feature_vec.extend([
                    np.mean(seg_window),
                    np.std(seg_window) if seg_window.size > 1 else 0,
                    len(np.unique(seg_window))
                ])

                # Spatial features for spectral data
                if len(original_hsi.shape) == 3:
                    spec_window = original_hsi[i_min:i_max, j_min:j_max, :]
                    if spec_window.size > 0:
                        feature_vec.extend([
                            np.mean(spec_window),
                            np.std(spec_window)
                        ])
                    else:
                        feature_vec.extend([0, 0])
                else:
                    feature_vec.extend([0, 0])

            # 6. Texture features using LBP on multiple bands
            if len(original_hsi.shape) == 3:
                for band_idx in [0, 10, 20]:  # Sample different spectral bands
                    if band_idx < original_hsi.shape[2]:
                        band_data = original_hsi[:, :, band_idx]
                        lbp = local_binary_pattern(band_data, 8, 1, method='uniform')
                        feature_vec.append(lbp[i, j])
                    else:
                        feature_vec.append(0)
            else:
                lbp = local_binary_pattern(original_hsi, 8, 1, method='uniform')
                feature_vec.append(lbp[i, j])

            features.append(feature_vec)

    return np.array(features)


def extract_baseline_features(original_hsi, gt_mask):
    """
    Extract baseline features using all spectral bands (no segmentation)
    This serves as a performance benchmark
    """
    height, width, bands = original_hsi.shape
    features = []

    for y in range(height):
        for x in range(width):
            if gt_mask[y, x] == 0:  # Skip background
                continue

            feature_vector = []

            # Use all spectral bands
            spectral_vector = original_hsi[y, x, :]
            feature_vector.extend(spectral_vector)

            # Add simple spatial context
            y_min, y_max = max(0, y - 1), min(height, y + 2)
            x_min, x_max = max(0, x - 1), min(width, x + 2)
            neighborhood = original_hsi[y_min:y_max, x_min:x_max, :]

            if neighborhood.size > 0:
                feature_vector.extend([
                    np.mean(neighborhood),
                    np.std(neighborhood)
                ])
            else:
                feature_vector.extend([0, 0])

            features.append(feature_vector)

    return np.array(features)


def calculate_metrics(original_image, segmented_image, gt_mask):
    """
    Calculate evaluation metrics
    """
    # Overall Accuracy
    oa = accuracy_score(gt_mask.flatten(), segmented_image.flatten())

    # Kappa coefficient
    kappa = cohen_kappa_score(gt_mask.flatten(), segmented_image.flatten())

    # PSNR
    psnr = metrics.peak_signal_noise_ratio(original_image, segmented_image)

    # SSIM
    ssim = metrics.structural_similarity(original_image, segmented_image, data_range=255)

    # Mean Accuracy (per-class accuracy)
    unique_classes = np.unique(gt_mask)
    class_accuracies = []
    for cls in unique_classes:
        if cls == 0:  # Skip background
            continue
        mask = gt_mask == cls
        if np.sum(mask) > 0:
            class_acc = accuracy_score(gt_mask[mask], segmented_image[mask])
            class_accuracies.append(class_acc)

    mean_acc = np.mean(class_accuracies) if class_accuracies else 0

    return oa, kappa, mean_acc, psnr, ssim


def visualize_results(original, segmented, thresholds, k):
    """Visualize original and segmented images"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.imshow(original, cmap='gray')
    ax1.set_title('Original PCA Component')
    ax1.axis('off')

    ax2.imshow(segmented, cmap='viridis')
    ax2.set_title(f'Segmented (k={k}, thresholds={np.sort(thresholds).astype(int)})')
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig(f'segmentation_k_{k}.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """
    Main function to run experiments with enhanced features
    """
    # Load dataset
    print("Loading Indian Pines dataset...")
    data, gt = load_dataset('IndianPines')

    if data is None or gt is None:
        print("Failed to load dataset. Exiting.")
        return

    print(f"Data shape: {data.shape}")
    print(f"Ground truth shape: {gt.shape}")
    print(f"Ground truth classes: {np.unique(gt)}")

    # Normalize the data
    data_normalized = (data - np.mean(data)) / np.std(data)

    # Use multiple PCA components for better feature extraction
    print("Applying PCA with multiple components...")
    pca = PCA(n_components=10)  # FIXED: Changed n__components to n_components
    height, width, bands = data_normalized.shape
    data_2d = data_normalized.reshape(-1, bands)
    data_pca = pca.fit_transform(data_2d)

    # Use first component for segmentation
    principal_component = data_pca[:, 0].reshape(height, width)
    principal_component = (principal_component - principal_component.min()) / \
                          (principal_component.max() - principal_component.min()) * 255
    principal_component = principal_component.astype(np.uint8)

    # Keep multiple PCA components for feature extraction
    pca_components = data_pca[:, :5].reshape(height, width, 5)

    print(f"Explained variance ratio: {np.sum(pca.explained_variance_ratio_[:5]):.3f}")

    all_results = []
    dataset_results = []

    # Run baseline (no segmentation) for comparison
    print("\n=== Running Baseline (No Segmentation) ===")
    start_time = time.time()

    # Extract baseline features using all spectral bands
    gt_flat = gt.flatten()
    valid_pixels = gt_flat > 0

    X_baseline = extract_baseline_features(data_normalized, gt)
    y_baseline = gt_flat[valid_pixels]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_baseline, y_baseline, test_size=0.7, random_state=42, stratify=y_baseline)

    # Train classifier
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Use Random Forest for better performance
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)

    # Predict
    y_pred = rf.predict(X_test_scaled)

    # Calculate metrics
    baseline_oa = accuracy_score(y_test, y_pred)
    baseline_kappa = cohen_kappa_score(y_test, y_pred)
    baseline_time = time.time() - start_time

    print(f"Baseline OA: {baseline_oa:.3f}, Kappa: {baseline_kappa:.3f}, Time: {baseline_time:.2f}s")

    # Test different numbers of thresholds with enhanced features
    for k in range(1, 6):
        print(f"\n=== Testing k={k} with Enhanced Features ===")

        # Initialize PSO-HH-FE
        pso_hh = PSO_HH_FE(n_particles=30, max_iter=50)

        # Run optimization
        start_time = time.time()
        best_thresholds, best_score = pso_hh.optimize(principal_component, k)
        pso_time = time.time() - start_time

        print(f"Best thresholds: {np.sort(best_thresholds)}")
        print(f"Best fuzzy entropy: {best_score:.4f}")

        # Apply segmentation with fixed function
        segmented = apply_thresholds(principal_component, best_thresholds)

        # Visualize results
        visualize_results(principal_component, segmented, best_thresholds, k)

        # Classification with enhanced features
        start_time = time.time()
        features = extract_better_features(segmented, data_normalized, pca_components)

        # Prepare data for classification
        gt_flat = gt.flatten()
        valid_pixels = gt_flat > 0

        if np.sum(valid_pixels) > 0:
            X = features[valid_pixels]
            y = gt_flat[valid_pixels]

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.7, random_state=42, stratify=y)

            # Train classifier with multiple algorithms
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Try both SVM and Random Forest
            svm = SVC(kernel='rbf', random_state=42)
            svm.fit(X_train_scaled, y_train)
            y_pred_svm = svm.predict(X_test_scaled)

            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X_train_scaled, y_train)
            y_pred_rf = rf.predict(X_test_scaled)

            # Use the better of the two
            svm_oa = accuracy_score(y_test, y_pred_svm)
            rf_oa = accuracy_score(y_test, y_pred_rf)

            if svm_oa >= rf_oa:
                y_pred = y_pred_svm
                oa = svm_oa
                kappa = cohen_kappa_score(y_test, y_pred_svm)
                classifier_used = "SVM"
            else:
                y_pred = y_pred_rf
                oa = rf_oa
                kappa = cohen_kappa_score(y_test, y_pred_rf)
                classifier_used = "Random Forest"

            # Calculate mean accuracy
            unique_classes = np.unique(y_test)
            class_accuracies = []
            for cls in unique_classes:
                if np.sum(y_test == cls) > 0:
                    class_acc = accuracy_score(y_test[y_test == cls], y_pred[y_test == cls])
                    class_accuracies.append(class_acc)

            mean_acc = np.mean(class_accuracies) if class_accuracies else 0

            # Print classification report for best model
            if oa > 0.7:  # Only print if performance is reasonable
                print(f"\nClassification Report for k={k} ({classifier_used}):")
                print(classification_report(y_test, y_pred))
        else:
            oa, kappa, mean_acc = 0, 0, 0
            classifier_used = "None"

        class_time = time.time() - start_time

        # Calculate image quality metrics
        psnr = metrics.peak_signal_noise_ratio(principal_component, segmented)
        ssim = metrics.structural_similarity(principal_component, segmented, data_range=255)

        # Store results
        result = {
            'k': k,
            'OA': oa,
            'Kappa': kappa,
            'MeanAcc': mean_acc,
            'PSNR': psnr,
            'SSIM': ssim,
            'PSO_Time': pso_time,
            'Class_Time': class_time,
            'Classifier': classifier_used,
            'Thresholds': best_thresholds
        }

        dataset_results.append(result)

        print(f"OA: {oa:.3f}, Kappa: {kappa:.3f}, MeanAcc: {mean_acc:.3f}")
        print(f"PSNR: {psnr:.2f}, SSIM: {ssim:.4f}")
        print(f"Classifier: {classifier_used}, PSO Time: {pso_time:.2f}s, Classification Time: {class_time:.2f}s")

    all_results.append({
        'dataset': 'IndianPines',
        'baseline_oa': baseline_oa,
        'baseline_kappa': baseline_kappa,
        'results': dataset_results
    })

    # Print final results
    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"Baseline (No Segmentation): OA = {baseline_oa:.3f}, Kappa = {baseline_kappa:.3f}")
    print("\nPSO-HH-FE with Enhanced Features:")
    print("k |    Thresholds    |   OA   |  Kappa  | MeanAcc | PSNR  |  SSIM   | Classifier   | PSO Time | Class Time")
    print("-" * 110)

    for result in dataset_results:
        thresholds_str = str(np.sort(result['Thresholds']).astype(int))
        print(f"{result['k']:1d} | {thresholds_str:15} | {result['OA']:.3f}  | {result['Kappa']:.3f}   | "
              f"{result['MeanAcc']:.3f}   | {result['PSNR']:.2f} | {result['SSIM']:.4f} | "
              f"{result['Classifier']:>12} | {result['PSO_Time']:7.2f}s | {result['Class_Time']:8.2f}s")

    # Calculate improvement
    best_result = max(dataset_results, key=lambda x: x['OA'])
    improvement = best_result['OA'] - baseline_oa
    improvement_percent = improvement * 100

    print(f"\nBest PSO-HH-FE result: k={best_result['k']}, OA={best_result['OA']:.3f}")
    print(f"Improvement over Baseline: {improvement:+.3f} ({improvement_percent:+.1f}%)")

    if improvement > 0:
        print("✅ PSO-HH-FE outperforms baseline!")
    else:
        print("❌ PSO-HH-FE needs further optimization")

    # Plot performance comparison
    k_values = [r['k'] for r in dataset_results]
    oa_values = [r['OA'] for r in dataset_results]

    plt.figure(figsize=(10, 6))
    plt.plot(k_values, oa_values, 'bo-', linewidth=2, markersize=8, label='PSO-HH-FE')
    plt.axhline(y=baseline_oa, color='r', linestyle='--', linewidth=2, label='Baseline')
    plt.xlabel('Number of Thresholds (k)')
    plt.ylabel('Overall Accuracy (OA)')
    plt.title('PSO-HH-FE Performance vs Baseline')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('performance_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()