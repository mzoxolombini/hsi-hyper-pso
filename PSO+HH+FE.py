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
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.measure import regionprops
import ssl
import warnings

# Disable SSL certificate verification
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings('ignore')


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


class Enhanced_PSO_HH_FE:
    """
    Enhanced PSO-HH-FE with improved feature extraction and optimization
    """

    def __init__(self, n_particles=40, max_iter=100, w_range=(0.9, 0.4), c1=2.0, c2=2.0):
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w_range = w_range
        self.c1 = c1
        self.c2 = c2

        # Enhanced hyperheuristic components
        self.heuristic_names = ['SimpleHC', 'SteepestHC', 'StochasticHC', 'FirstChoiceHC', 'RandomRestart']
        self.heuristic_scores = np.ones(5)
        self.last_used = np.zeros(5)
        self.improvement_history = [[] for _ in range(5)]

        # Enhanced parameters
        self.temperature = 1.0
        self.tabu_list = []
        self.tabu_tenure = 8

        # Enhanced weights for better balance
        self.weights = (0.5, 0.3, 0.2)  # Emphasize recent performance

        # Stagnation detection
        self.non_improving_count = 0
        self.stagnation_window = 15

    def enhanced_fuzzy_entropy(self, image, thresholds):
        """
        Enhanced fuzzy entropy with better region modeling
        """
        if len(thresholds) == 0:
            return 0

        thresholds = np.unique(np.sort(thresholds))
        if len(thresholds) == 0:
            return 0

        # Enhanced normalization
        img_norm = (image - np.percentile(image, 1)) / (np.percentile(image, 99) - np.percentile(image, 1) + 1e-8)
        img_norm = np.clip(img_norm, 0, 1)

        # Enhanced histogram with more bins
        hist, bin_edges = np.histogram(img_norm, bins=256, range=(0, 1))
        hist = hist.astype(float) / (np.sum(hist) + 1e-8)

        total_entropy = 0
        num_regions = len(thresholds) + 1
        thresholds_norm = thresholds / 255.0

        for region_idx in range(num_regions):
            if region_idx == 0:
                region_mask = (bin_edges[:-1] <= thresholds_norm[0])
            elif region_idx == num_regions - 1:
                region_mask = (bin_edges[:-1] > thresholds_norm[-1])
            else:
                region_mask = ((bin_edges[:-1] > thresholds_norm[region_idx - 1]) &
                               (bin_edges[:-1] <= thresholds_norm[region_idx]))

            if not np.any(region_mask):
                continue

            region_hist = hist[region_mask]
            region_bins = bin_edges[:-1][region_mask]

            # Enhanced region modeling
            region_mean = np.average(region_bins, weights=region_hist)
            region_std = np.sqrt(np.average((region_bins - region_mean) ** 2, weights=region_hist))

            # Adaptive sigma based on region characteristics
            sigma = max(0.05, region_std * 1.5)

            distances = np.abs(region_bins - region_mean)
            membership = np.exp(-0.5 * (distances / sigma) ** 2)
            membership = np.clip(membership, 0.01, 0.99)

            # Enhanced entropy calculation
            region_entropy = -np.sum(region_hist * membership * np.log(region_hist * membership + 1e-12))
            total_entropy += region_entropy

        return total_entropy

    def enhanced_initialize_particles(self, k, image):
        """
        Enhanced particle initialization using image statistics
        """
        # Use dynamic percentiles based on image content
        min_val, max_val = np.percentile(image, [2, 98])
        dynamic_range = max_val - min_val

        percentiles = np.linspace(15, 85, k + 2)[1:-1]
        initial_thresholds = np.percentile(image, percentiles)

        positions = np.zeros((self.n_particles, k))
        for i in range(self.n_particles):
            # Adaptive noise scaling
            noise_scale = max(8, dynamic_range / (k * 2))
            noise = np.random.normal(0, noise_scale, k)
            positions[i] = np.clip(initial_thresholds + noise, min_val + 5, max_val - 5)
            positions[i] = np.sort(positions[i])

            # Enhanced separation
            min_sep = max(8, dynamic_range / (k * 4))
            for j in range(1, k):
                if positions[i, j] - positions[i, j - 1] < min_sep:
                    positions[i, j] = positions[i, j - 1] + min_sep

        velocities = np.random.uniform(-6, 6, (self.n_particles, k))
        personal_best_positions = positions.copy()
        personal_best_scores = np.full(self.n_particles, -np.inf)

        return positions, velocities, personal_best_positions, personal_best_scores

    # Enhanced heuristic methods
    def enhanced_simple_hill_climbing(self, position, image, step_size=2):
        current_fitness = self.enhanced_fuzzy_entropy(image, position)
        best_position = position.copy()
        best_fitness = current_fitness

        for i in range(len(position)):
            # Try increasing with adaptive step
            candidate = position.copy()
            candidate[i] = min(np.percentile(image, 95), candidate[i] + step_size)
            candidate_fitness = self.enhanced_fuzzy_entropy(image, candidate)
            if candidate_fitness > best_fitness:
                best_position = candidate.copy()
                best_fitness = candidate_fitness

            # Try decreasing
            candidate = position.copy()
            candidate[i] = max(np.percentile(image, 5), candidate[i] - step_size)
            candidate_fitness = self.enhanced_fuzzy_entropy(image, candidate)
            if candidate_fitness > best_fitness:
                best_position = candidate.copy()
                best_fitness = candidate_fitness

        return best_position

    def enhanced_steepest_ascent_hill_climbing(self, position, image):
        current_fitness = self.enhanced_fuzzy_entropy(image, position)
        best_position = position.copy()
        best_fitness = current_fitness

        step_sizes = [1, 2, 3]
        for step in step_sizes:
            for i in range(len(position)):
                # Try both directions
                for direction in [-1, 1]:
                    candidate = position.copy()
                    candidate[i] += direction * step
                    candidate[i] = np.clip(candidate[i], np.percentile(image, 2), np.percentile(image, 98))
                    candidate = np.sort(candidate)

                    candidate_fitness = self.enhanced_fuzzy_entropy(image, candidate)
                    if candidate_fitness > best_fitness:
                        best_position = candidate.copy()
                        best_fitness = candidate_fitness

        return best_position if best_fitness > current_fitness else position

    def enhanced_stochastic_hill_climbing(self, position, image):
        current_fitness = self.enhanced_fuzzy_entropy(image, position)

        # Adaptive mutation based on temperature
        mutation_scale = max(3, 10 * self.temperature)
        new_position = position + np.random.normal(0, mutation_scale, position.shape)
        new_position = np.clip(new_position, np.percentile(image, 5), np.percentile(image, 95))
        new_position = np.sort(new_position)

        new_fitness = self.enhanced_fuzzy_entropy(image, new_position)

        if new_fitness > current_fitness:
            return new_position
        else:
            # Small chance to accept worse solution
            if np.random.random() < 0.1 * self.temperature:
                return new_position
        return position

    def enhanced_first_choice_hill_climbing(self, position, image, max_trials=10):
        current_fitness = self.enhanced_fuzzy_entropy(image, position)

        for trial in range(max_trials):
            # Adaptive trial strategy
            mutation_power = max(2, 8 * (1 - trial / max_trials))
            new_position = position + np.random.normal(0, mutation_power, position.shape)
            new_position = np.clip(new_position, np.percentile(image, 5), np.percentile(image, 95))
            new_position = np.sort(new_position)

            new_fitness = self.enhanced_fuzzy_entropy(image, new_position)

            if new_fitness > current_fitness:
                return new_position

        return position

    def enhanced_random_restart(self, position, k, image):
        min_val, max_val = np.percentile(image, [5, 95])

        # Use histogram-based initialization
        hist, bins = np.histogram(image, bins=min(50, k * 10))
        cum_hist = np.cumsum(hist) / np.sum(hist)

        quantiles = np.linspace(0.1, 0.9, k + 2)[1:-1]
        new_position = []

        for q in quantiles:
            idx = np.searchsorted(cum_hist, q)
            if idx < len(bins) - 1:
                base_val = bins[idx]
                # Controlled variation
                variation = np.random.normal(0, (max_val - min_val) / (k * 3))
                new_position.append(np.clip(base_val + variation, min_val, max_val))
            else:
                new_position.append(np.random.uniform(min_val, max_val))

        return np.sort(np.array(new_position))

    def enhanced_choice_function(self, heuristic_idx, iteration):
        """
        Enhanced choice function with better performance metrics
        """
        # Recent performance with decay
        if self.improvement_history[heuristic_idx]:
            recent_improvements = self.improvement_history[heuristic_idx][-5:]
            # Apply exponential decay to older improvements
            weights = np.exp(-0.5 * np.arange(len(recent_improvements))[::-1])
            weights = weights / np.sum(weights)
            recent_perf = np.average(recent_improvements, weights=weights)
        else:
            recent_perf = 0.3

        # Enhanced time factor with normalization
        time_factor = (iteration - self.last_used[heuristic_idx]) / max(1, iteration)

        # Enhanced diversity factor
        recent_iterations = max(5, iteration // 10)
        usage_count = np.sum([1 for hu in self.last_used if hu > iteration - recent_iterations])
        diversity_factor = 1.0 / (usage_count + 1)

        # Apply enhanced weights
        alpha, beta, gamma = self.weights
        score = alpha * recent_perf + beta * diversity_factor + gamma * time_factor

        return score

    def optimize(self, image, k):
        """
        Enhanced optimization loop
        """
        print(f"  Starting ENHANCED optimization for k={k}...")

        # Initialize particles
        positions, velocities, personal_best_positions, personal_best_scores = \
            self.enhanced_initialize_particles(k, image)

        global_best_position = None
        global_best_score = -np.inf
        previous_global_best = -np.inf
        self.non_improving_count = 0

        # Find initial best
        for i in range(self.n_particles):
            score = self.enhanced_fuzzy_entropy(image, positions[i])
            personal_best_scores[i] = score
            if score > global_best_score:
                global_best_score = score
                global_best_position = positions[i].copy()

        # Enhanced main optimization loop
        for iteration in range(self.max_iter):
            # Enhanced parameter adaptation
            w = self.w_range[0] - (self.w_range[0] - self.w_range[1]) * (iteration / self.max_iter) ** 0.5
            self.temperature = max(0.1, 1.0 - (iteration / self.max_iter))

            # Enhanced PSO updates
            for i in range(self.n_particles):
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 self.c1 * r1 * (personal_best_positions[i] - positions[i]) +
                                 self.c2 * r2 * (global_best_position - positions[i]))

                # Enhanced velocity clamping
                vel_max = 12 * (1 - iteration / self.max_iter) + 3
                velocities[i] = np.clip(velocities[i], -vel_max, vel_max)

                positions[i] = positions[i] + velocities[i]

                # Enhanced position clamping
                min_val, max_val = np.percentile(image, [2, 98])
                positions[i] = np.clip(positions[i], min_val, max_val)
                positions[i] = np.sort(positions[i])

                current_fitness = self.enhanced_fuzzy_entropy(image, positions[i])

                if current_fitness > personal_best_scores[i]:
                    personal_best_scores[i] = current_fitness
                    personal_best_positions[i] = positions[i].copy()

                    if current_fitness > global_best_score:
                        global_best_score = current_fitness
                        global_best_position = positions[i].copy()

            # Enhanced stagnation detection
            if global_best_score <= previous_global_best + 1e-8:
                self.non_improving_count += 1
            else:
                self.non_improving_count = max(0, self.non_improving_count - 2)
            previous_global_best = global_best_score

            is_stagnated = self.non_improving_count > self.stagnation_window

            # Enhanced hyperheuristic application
            if iteration % 7 == 0 and iteration > 10:  # Slightly varied frequency
                # Adaptive weight adjustment
                if iteration < self.max_iter * 0.3:  # Early phase
                    self.weights = (0.6, 0.3, 0.1)  # Focus on performance
                elif is_stagnated:  # Stagnation
                    self.weights = (0.2, 0.7, 0.1)  # Focus on diversity
                else:  # Middle/late phase
                    self.weights = (0.5, 0.3, 0.2)  # Balanced

                # Select heuristic
                heuristic_scores = [self.enhanced_choice_function(i, iteration) for i in range(5)]
                selected_heuristic = np.argmax(heuristic_scores)
                self.last_used[selected_heuristic] = iteration

                # Apply to multiple particles based on stagnation
                num_particles_to_enhance = 3 if not is_stagnated else 6
                top_indices = np.argsort(personal_best_scores)[-num_particles_to_enhance:]

                for idx in top_indices:
                    current_position = personal_best_positions[idx].copy()
                    current_fitness = personal_best_scores[idx]

                    # Apply selected heuristic
                    if selected_heuristic == 0:
                        new_position = self.enhanced_simple_hill_climbing(current_position, image)
                    elif selected_heuristic == 1:
                        new_position = self.enhanced_steepest_ascent_hill_climbing(current_position, image)
                    elif selected_heuristic == 2:
                        new_position = self.enhanced_stochastic_hill_climbing(current_position, image)
                    elif selected_heuristic == 3:
                        new_position = self.enhanced_first_choice_hill_climbing(current_position, image)
                    else:  # Random Restart
                        new_position = self.enhanced_random_restart(current_position, k, image)

                    new_fitness = self.enhanced_fuzzy_entropy(image, new_position)
                    improvement = new_fitness - current_fitness

                    # Enhanced move acceptance
                    accepted = False
                    candidate_hash = hash(tuple(np.round(new_position, 1).astype(float)))

                    if new_fitness > current_fitness:
                        accepted = True
                    elif candidate_hash not in self.tabu_list:
                        # Enhanced probabilistic acceptance for non-improving moves
                        if selected_heuristic == 4:  # Random Restart - usually accept
                            accepted = np.random.random() < 0.8
                        elif selected_heuristic == 2:  # Stochastic HC - temperature-based
                            df = current_fitness - new_fitness
                            acceptance_prob = np.exp(-df / max(0.05, self.temperature))
                            accepted = np.random.random() < acceptance_prob
                        elif improvement > -0.1:  # Small degradation
                            accepted = np.random.random() < 0.3 * self.temperature

                    if accepted:
                        if new_fitness <= current_fitness:
                            self.tabu_list.append(candidate_hash)
                            if len(self.tabu_list) > self.tabu_tenure:
                                self.tabu_list.pop(0)

                        personal_best_positions[idx] = new_position
                        personal_best_scores[idx] = new_fitness

                        # Update history
                        self.improvement_history[selected_heuristic].append(max(0, improvement))
                        if len(self.improvement_history[selected_heuristic]) > 8:
                            self.improvement_history[selected_heuristic].pop(0)

                        if new_fitness > global_best_score:
                            global_best_score = new_fitness
                            global_best_position = new_position.copy()
                            self.non_improving_count = 0

            # Enhanced progress reporting
            if iteration % 25 == 0 or iteration == self.max_iter - 1:
                print(f"    Iteration {iteration}/{self.max_iter}, Best Fitness: {global_best_score:.4f}")
                if is_stagnated:
                    print(f"      [Stagnation: {self.non_improving_count} iterations]")

        print(f"  Completed ENHANCED optimization for k={k}")
        print(f"  Final thresholds: {np.sort(global_best_position).astype(int)}")
        print(f"  Final fitness: {global_best_score:.4f}")
        return global_best_position, global_best_score


def apply_enhanced_thresholds(image, thresholds):
    """Apply thresholds with enhanced handling"""
    if len(thresholds) == 0:
        return np.zeros_like(image, dtype=np.uint8)

    segmented = np.zeros_like(image, dtype=np.uint8)
    thresholds = np.sort(thresholds)

    # Create enhanced segmentation
    for i in range(len(thresholds) + 1):
        if i == 0:
            mask = image <= thresholds[0]
        elif i == len(thresholds):
            mask = image > thresholds[-1]
        else:
            mask = (image > thresholds[i - 1]) & (image <= thresholds[i])
        segmented[mask] = i

    return segmented


def extract_enhanced_features(segmented, original_hsi, pca_components):
    """
    Enhanced feature extraction with better spectral and spatial features
    """
    features = []
    height, width = segmented.shape
    bands = original_hsi.shape[2] if len(original_hsi.shape) == 3 else 1

    # Precompute enhanced region properties
    from scipy import ndimage
    unique_segments = np.unique(segmented)
    segment_properties = {}

    for seg_id in unique_segments:
        mask = segmented == seg_id
        segment_properties[seg_id] = {
            'size': np.sum(mask),
            'spectral_mean': np.mean(original_hsi[mask, :], axis=0) if len(original_hsi.shape) == 3 else np.mean(
                original_hsi[mask])
        }

    # Enhanced GLCM computation
    try:
        glcm = graycomatrix(segmented, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                            levels=min(64, len(unique_segments) + 1), symmetric=True, normed=True)
        contrast = np.mean(graycoprops(glcm, 'contrast'))
        dissimilarity = np.mean(graycoprops(glcm, 'dissimilarity'))
        homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
        energy = np.mean(graycoprops(glcm, 'energy'))
        correlation = np.mean(graycoprops(glcm, 'correlation'))
    except:
        contrast = dissimilarity = homogeneity = energy = correlation = 0.5

    # Enhanced feature extraction per pixel
    for i in range(height):
        for j in range(width):
            feature_vec = []
            segment_id = segmented[i, j]

            # 1. Enhanced segment features
            feature_vec.append(segment_id)
            if segment_id in segment_properties:
                norm_size = segment_properties[segment_id]['size'] / (height * width)
                feature_vec.append(norm_size)

                # Segment spectral properties
                if len(original_hsi.shape) == 3:
                    seg_spectrum = segment_properties[segment_id]['spectral_mean']
                    feature_vec.extend([np.mean(seg_spectrum), np.std(seg_spectrum)])
            else:
                feature_vec.extend([0, 0, 0])

            # 2. Enhanced spectral features from original HSI
            if len(original_hsi.shape) == 3:
                pixel_spectrum = original_hsi[i, j, :]

                # Basic statistics
                feature_vec.extend([
                    np.mean(pixel_spectrum),
                    np.std(pixel_spectrum),
                    np.median(pixel_spectrum),
                    np.percentile(pixel_spectrum, 25),
                    np.percentile(pixel_spectrum, 75),
                    np.max(pixel_spectrum) - np.min(pixel_spectrum)  # Range
                ])

                # Enhanced spectral shape features
                if len(pixel_spectrum) > 10:
                    first_deriv = np.diff(pixel_spectrum)
                    second_deriv = np.diff(first_deriv)

                    feature_vec.extend([
                        np.mean(first_deriv),
                        np.std(first_deriv),
                        np.mean(second_deriv),
                        np.std(second_deriv)
                    ])

                    # Enhanced vegetation indices
                    if len(pixel_spectrum) > 60:
                        # Common hyperspectral bands for vegetation
                        red = np.mean(pixel_spectrum[25:35])  # ~670nm
                        nir = np.mean(pixel_spectrum[45:55])  # ~800nm
                        green = np.mean(pixel_spectrum[15:25])  # ~550nm
                        blue = np.mean(pixel_spectrum[5:15])  # ~450nm

                        ndvi = (nir - red) / (nir + red + 1e-8)
                        gndvi = (nir - green) / (nir + green + 1e-8)
                        ndwi = (green - nir) / (green + nir + 1e-8)

                        feature_vec.extend([ndvi, gndvi, ndwi])
                    else:
                        feature_vec.extend([0, 0, 0])
                else:
                    feature_vec.extend([0, 0, 0, 0, 0, 0])
            else:
                # For single band
                feature_vec.extend(
                    [original_hsi[i, j], 0, original_hsi[i, j], original_hsi[i, j], original_hsi[i, j], 0])
                feature_vec.extend([0, 0, 0, 0, 0, 0, 0])

            # 3. Enhanced spatial context features
            for window_size in [3, 5, 7]:  # Multiple scales
                i_min = max(0, i - window_size // 2)
                i_max = min(height, i + window_size // 2 + 1)
                j_min = max(0, j - window_size // 2)
                j_max = min(width, j + window_size // 2 + 1)

                seg_window = segmented[i_min:i_max, j_min:j_max]
                if seg_window.size > 0:
                    feature_vec.extend([
                        np.mean(seg_window),
                        np.std(seg_window),
                        len(np.unique(seg_window)) / (window_size * window_size),
                        np.median(seg_window)
                    ])
                else:
                    feature_vec.extend([0, 0, 0, 0])

            # 4. Enhanced texture features
            feature_vec.extend([contrast, dissimilarity, homogeneity, energy, correlation])

            # 5. Enhanced LBP texture
            if len(original_hsi.shape) == 3:
                for band_idx in [0, bands // 4, bands // 2, 3 * bands // 4]:  # Strategic band selection
                    if band_idx < bands:
                        band_data = original_hsi[:, :, band_idx]
                        try:
                            lbp = local_binary_pattern(band_data, 8, 1, method='uniform')
                            feature_vec.append(lbp[i, j] / 58.0)  # Normalized
                        except:
                            feature_vec.append(0)
                    else:
                        feature_vec.append(0)
            else:
                feature_vec.extend([0, 0, 0, 0])

            # 6. Enhanced PCA features
            if pca_components is not None:
                for comp_idx in range(min(5, pca_components.shape[2])):
                    feature_vec.append(pca_components[i, j, comp_idx])

            features.append(feature_vec)

    return np.array(features)


def main_enhanced():
    """
    Main function with enhanced methodology
    """
    print("Loading Indian Pines dataset...")
    data, gt = load_dataset('IndianPines')

    if data is None or gt is None:
        print("Failed to load dataset. Exiting.")
        return

    print(f"Data shape: {data.shape}")
    print(f"Ground truth shape: {gt.shape}")

    # Enhanced data normalization
    data_normalized = (data - np.mean(data, axis=(0, 1))) / (np.std(data, axis=(0, 1)) + 1e-8)
    data_normalized = np.nan_to_num(data_normalized)

    # Enhanced PCA with more components
    print("Applying Enhanced PCA...")
    height, width, bands = data_normalized.shape
    data_2d = data_normalized.reshape(-1, bands)
    pca = PCA(n_components=15)  # More components for better feature preservation
    data_pca = pca.fit_transform(data_2d)

    # Use first principal component for segmentation
    principal_component = data_pca[:, 0].reshape(height, width)
    # Enhanced normalization for segmentation
    pc_min, pc_max = np.percentile(principal_component, [2, 98])
    principal_component = (principal_component - pc_min) / (pc_max - pc_min) * 255
    principal_component = np.clip(principal_component, 0, 255).astype(np.uint8)

    # Keep more PCA components for features
    pca_components = data_pca[:, :8].reshape(height, width, 8)

    print(f"Explained variance: {np.sum(pca.explained_variance_ratio_[:8]):.3f}")

    # Run enhanced baseline
    print("\n=== Running Enhanced Baseline ===")
    start_time = time.time()

    gt_flat = gt.flatten()
    valid_pixels = gt_flat > 0

    X_baseline = data_normalized.reshape(-1, bands)[valid_pixels]
    y_baseline = gt_flat[valid_pixels]

    X_train, X_test, y_train, y_test = train_test_split(
        X_baseline, y_baseline, test_size=0.7, random_state=42, stratify=y_baseline)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Enhanced baseline with tuned RF
    rf = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5,
                                random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    y_pred = rf.predict(X_test_scaled)

    baseline_oa = accuracy_score(y_test, y_pred)
    baseline_kappa = cohen_kappa_score(y_test, y_pred)
    baseline_time = time.time() - start_time

    print(f"Enhanced Baseline OA: {baseline_oa:.3f}, Kappa: {baseline_kappa:.3f}, Time: {baseline_time:.2f}s")

    # Test Enhanced PSO
    results = []

    for k in [2, 3, 4, 5]:  # Extended range
        print(f"\n=== Testing ENHANCED PSO with k={k} ===")

        pso = Enhanced_PSO_HH_FE(n_particles=40, max_iter=100)

        start_time = time.time()
        best_thresholds, best_score = pso.optimize(principal_component, k)
        pso_time = time.time() - start_time

        print(f"Optimized thresholds: {np.sort(best_thresholds).astype(int)}")

        # Apply enhanced segmentation
        segmented = apply_enhanced_thresholds(principal_component, best_thresholds)

        # Extract enhanced features
        start_time = time.time()
        features = extract_enhanced_features(segmented, data_normalized, pca_components)
        feature_time = time.time() - start_time

        # Enhanced classification
        X = features[valid_pixels]
        y = gt_flat[valid_pixels]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.7, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Try multiple classifiers with enhanced parameters
        classifiers = {
            'SVM': SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
            'RF': RandomForestClassifier(n_estimators=150, max_depth=25,
                                         min_samples_split=3, random_state=42, n_jobs=-1)
        }

        best_oa = 0
        best_classifier = None
        best_pred = None

        for name, clf in classifiers.items():
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
            oa = accuracy_score(y_test, y_pred)

            if oa > best_oa:
                best_oa = oa
                best_classifier = name
                best_pred = y_pred

        kappa = cohen_kappa_score(y_test, best_pred)

        # Calculate enhanced metrics
        unique_classes = np.unique(y_test)
        class_accuracies = []
        for cls in unique_classes:
            if np.sum(y_test == cls) > 0:
                class_acc = accuracy_score(y_test[y_test == cls], best_pred[y_test == cls])
                class_accuracies.append(class_acc)
        mean_acc = np.mean(class_accuracies) if class_accuracies else 0

        psnr = metrics.peak_signal_noise_ratio(principal_component, segmented)
        ssim = metrics.structural_similarity(principal_component, segmented, data_range=255)

        result = {
            'k': k,
            'OA': best_oa,
            'Kappa': kappa,
            'MeanAcc': mean_acc,
            'PSNR': psnr,
            'SSIM': ssim,
            'PSO_Time': pso_time,
            'Feature_Time': feature_time,
            'Classifier': best_classifier,
            'Thresholds': best_thresholds
        }

        results.append(result)

        print(f"Enhanced Results: OA={best_oa:.3f}, Kappa={kappa:.3f}, MeanAcc={mean_acc:.3f}")
        print(f"Quality: PSNR={psnr:.2f}, SSIM={ssim:.4f}")
        print(f"Times: PSO={pso_time:.2f}s, Features={feature_time:.2f}s")

    # Print enhanced comparison
    print("\n" + "=" * 90)
    print("ENHANCED METHODOLOGY RESULTS SUMMARY")
    print("=" * 90)
    print("Key Enhancements:")
    print("  ✅ Enhanced fuzzy entropy with adaptive region modeling")
    print("  ✅ Improved particle initialization using dynamic percentiles")
    print("  ✅ Advanced feature extraction with spectral indices and multi-scale spatial features")
    print("  ✅ Enhanced hyperheuristic with better stagnation handling")
    print("  ✅ Multiple classifier approach with tuned parameters")
    print("  ✅ Extended k range [2, 3, 4, 5] for better exploration\n")

    print(f"Enhanced Baseline: OA = {baseline_oa:.3f}, Kappa = {baseline_kappa:.3f}")
    print("\nEnhanced PSO-HH-FE Results:")
    print("k |    Thresholds    |   OA   |  Kappa  | MeanAcc | PSNR  |  SSIM   | Classifier")
    print("-" * 90)

    for result in results:
        thresholds_str = str(np.sort(result['Thresholds']).astype(int))
        print(f"{result['k']:1d} | {thresholds_str:15} | {result['OA']:.3f}  | {result['Kappa']:.3f}   | "
              f"{result['MeanAcc']:.3f}   | {result['PSNR']:.2f} | {result['SSIM']:.4f} | "
              f"{result['Classifier']:>8}")

    best_result = max(results, key=lambda x: x['OA'])
    improvement = best_result['OA'] - baseline_oa

    print(f"\nBest enhanced result: k={best_result['k']}, OA={best_result['OA']:.3f}")
    print(f"Improvement over baseline: {improvement:+.3f} ({improvement * 100:+.1f}%)")

    if improvement > 0.05:
        print("🎉 OUTSTANDING: Enhanced methodology achieved significant improvement!")
    elif improvement > 0.02:
        print("✅ EXCELLENT: Clear improvement with enhanced features!")
    elif improvement > 0:
        print("👍 GOOD: Modest improvement achieved.")
    else:
        print("🔧 Further optimization opportunities identified.")

    # Enhanced visualization
    plt.figure(figsize=(20, 5))

    plt.subplot(1, 4, 1)
    plt.imshow(principal_component, cmap='viridis')
    plt.title('First Principal Component')
    plt.axis('off')

    best_segmented = apply_enhanced_thresholds(principal_component, best_result['Thresholds'])

    plt.subplot(1, 4, 2)
    plt.imshow(best_segmented, cmap='nipy_spectral')
    plt.title(f'Best Segmentation (k={best_result["k"]}, OA={best_result["OA"]:.3f})')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.imshow(gt, cmap='nipy_spectral')
    plt.title('Ground Truth')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    # Show classification result for best method
    best_mask = np.zeros_like(gt, dtype=bool)
    best_mask.flat[valid_pixels] = True
    classification_map = np.zeros_like(gt, dtype=np.uint8)
    classification_map[best_mask] = best_pred + 1  # +1 to avoid 0 background

    plt.imshow(classification_map, cmap='nipy_spectral')
    plt.title(f'Classification Map ({best_result["Classifier"]})')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main_enhanced()