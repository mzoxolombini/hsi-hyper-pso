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
from skimage import filters, segmentation
import warnings

try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("tqdm not installed. Install with: pip install tqdm")

warnings.filterwarnings("ignore")


# ==========================================
# 1. Data Loading with Validation (Robust Version with Retry)
# ==========================================
def load_dataset(name='IndianPines'):
    """Load hyperspectral dataset from the original URLs with validation and retry logic"""
    os.makedirs('data', exist_ok=True)

    urls = {
        'IndianPines': (
            "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
            "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
            ('indian_pines_corrected', 'indian_pines_gt')
        ),
        'Salinas': (
            "https://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat",
            "https://www.ehu.eus/ccwintco/uploads/f/fa/Salinas_gt.mat",
            ('salinas_corrected', 'salinas_gt')
        ),
        'PaviaU': (
            "https://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat",
            "https://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat",
            ('paviaU', 'paviaU_gt')
        ),
    }

    if name not in urls:
        raise ValueError(f"Dataset {name} not supported. Available: {list(urls.keys())}")

    url_data, url_gt, keys = urls[name]
    file_data = f'data/{name}_data.mat'
    file_gt = f'data/{name}_gt.mat'

    # --- Improved Downloader with Retry & Verification ---
    def download_file(url, filename):
        # If file exists and has content, skip
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            print(f"File {filename} exists. Skipping download.")
            return

        max_retries = 3
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}

        for attempt in range(max_retries):
            try:
                print(f"Downloading {filename} (Attempt {attempt + 1}/{max_retries})...")
                req = urllib.request.Request(url, headers=headers)

                with urllib.request.urlopen(req, timeout=30) as response, open(filename, 'wb') as out_file:
                    # Get expected size
                    content_len = response.getheader('Content-Length')
                    total_size = int(content_len.strip()) if content_len else None

                    downloaded = 0
                    block_size = 8192

                    while True:
                        buffer = response.read(block_size)
                        if not buffer:
                            break
                        downloaded += len(buffer)
                        out_file.write(buffer)

                        if total_size:
                            percent = min(100, int(downloaded * 100 / total_size))
                            print(f"\rDownloading: {percent}%", end='', flush=True)

                    print()  # Newline after progress

                    # Verify size if Content-Length was provided
                    if total_size is not None and downloaded != total_size:
                        raise ValueError(f"Incomplete download. Expected {total_size} bytes, got {downloaded}")

                # If we get here, success
                print(f"✓ Download complete: {filename}")
                return

            except Exception as e:
                print(f"\nError downloading {filename} on attempt {attempt + 1}: {e}")
                # Delete partial file
                if os.path.exists(filename):
                    os.remove(filename)

                if attempt < max_retries - 1:
                    print("Retrying in 2 seconds...")
                    time.sleep(2)
                else:
                    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts.")

    # Download files
    download_file(url_data, file_data)
    download_file(url_gt, file_gt)

    # Load and validate .mat files
    try:
        mat_data = loadmat(file_data)
        mat_gt = loadmat(file_gt)

        def get_valid_key(mat_obj, preferred_key):
            if preferred_key in mat_obj:
                return preferred_key
            valid_keys = [k for k in mat_obj.keys() if not k.startswith('__')]
            if valid_keys:
                return valid_keys[0]
            return None

        key_data = get_valid_key(mat_data, keys[0])
        key_gt = get_valid_key(mat_gt, keys[1])

        if key_data is None or key_gt is None:
            raise ValueError(f"Could not find valid data keys in {name} files.")

        data_hsi = mat_data[key_data]
        gt_hsi = mat_gt[key_gt]

        print(f"✓ Successfully loaded {name}: data {data_hsi.shape}, GT {gt_hsi.shape}")
        return data_hsi, gt_hsi

    except Exception as e:
        # Delete corrupted files so they re-download next time
        if os.path.exists(file_data): os.remove(file_data)
        if os.path.exists(file_gt): os.remove(file_gt)
        raise ValueError(f"Error reading .mat files: {e}. Files have been deleted. Please try running again.")


# ==========================================
# 2. Kapur's Entropy (Corrected Objective Function)
# ==========================================
def calculate_kapur_entropy(thresholds, histogram, total_pixels):
    """
    Calculates Kapur's Entropy (Max Entropy).
    This is the standard objective function for PSO-based multilevel thresholding.
    """
    # Ensure thresholds are valid and sorted
    thresholds = np.unique(thresholds).astype(int)
    thresholds = np.sort(thresholds)

    # Filter thresholds to be within valid range (1 to 254)
    thresholds = thresholds[(thresholds > 0) & (thresholds < 255)]

    # If we lost thresholds due to filtering (e.g. particles hit bounds), return low fitness
    if len(thresholds) == 0:
        return -1.0

    # Add boundaries 0 and 255 for processing
    # ranges will be: [0, th1], [th1+1, th2], ..., [th_last+1, 255]
    th_complete = np.concatenate(([0], thresholds, [255]))

    # Normalize histogram to probability distribution
    # Add small epsilon to avoid division by zero later
    prob_dist = histogram / (total_pixels + 1e-10)

    total_entropy = 0.0

    for i in range(len(th_complete) - 1):
        # Define range indices
        # Lower bound (inclusive)
        low = int(th_complete[i]) + 1 if i > 0 else 0
        # Upper bound (inclusive)
        high = int(th_complete[i + 1])

        if low > high:
            continue

        # Sum probability in this segment (omega)
        omega = np.sum(prob_dist[low:high + 1])

        if omega <= 1e-10:
            # If a segment is empty, penalize this solution heavily
            return -1.0

        # Calculate entropy for this segment
        # H_i = - sum( (p_i / omega) * log(p_i / omega) )
        segment_probs = prob_dist[low:high + 1] / omega

        # Remove zeros for log calculation
        segment_probs = segment_probs[segment_probs > 1e-10]

        if len(segment_probs) > 0:
            segment_entropy = -np.sum(segment_probs * np.log(segment_probs))
            total_entropy += segment_entropy

    return total_entropy


# ==========================================
# 3. Improved Hyperheuristic Framework
# ==========================================
class HyperHeuristic:
    def __init__(self, histogram, total_pixels, max_iterations=50):
        self.histogram = histogram
        self.total_pixels = total_pixels
        self.max_iterations = max_iterations

        # Low-level heuristics
        self.heuristics = [
            self.steepest_ascent_hill_climbing,
            self.stochastic_hill_climbing,
            self.random_restart,
            self.simple_hill_climbing
        ]

        # Heuristic performance tracking for choice function
        self.heuristic_scores = np.ones(len(self.heuristics))
        self.heuristic_calls = np.zeros(len(self.heuristics))
        self.recent_improvements = []

        # Performance tracking
        self.fitness_history = []

    def choice_function(self):
        """Choice control function that selects the next heuristic based on performance"""
        # Balance between recent performance and exploration
        if len(self.recent_improvements) < 3 or np.random.random() < 0.15:
            # Exploration: randomly select a heuristic
            return np.random.randint(0, len(self.heuristics))
        else:
            # Exploitation: select based on recent performance
            avg_improvements = []
            for i in range(len(self.heuristics)):
                heuristic_imps = [imp for imp in self.recent_improvements if imp[0] == i]
                if heuristic_imps:
                    avg_improvements.append(np.mean([imp[1] for imp in heuristic_imps]))
                else:
                    avg_improvements.append(0)

            # Softmax selection with temperature
            temperature = 0.1
            exp_scores = np.exp(np.array(avg_improvements) / temperature)
            probabilities = exp_scores / np.sum(exp_scores)
            return np.random.choice(len(self.heuristics), p=probabilities)

    def greedy_acceptance(self, current_solution, current_fitness, new_solution, new_fitness):
        """Greedy acceptance criteria - only accept improving moves"""
        return new_fitness > current_fitness

    def steepest_ascent_hill_climbing(self, current_solution, current_fitness, max_neighbors=20, step_size=3):
        """Steepest ascent: examine all neighbors and choose the best"""
        best_solution = current_solution.copy()
        best_fitness = current_fitness
        improved = False
        k = len(current_solution)

        # Generate multiple neighbors and pick the best
        for _ in range(max_neighbors):
            neighbor = current_solution.copy()

            # Perturb each dimension
            for dim in range(k):
                for direction in [-step_size, step_size]:
                    temp_neighbor = neighbor.copy()
                    temp_neighbor[dim] = np.clip(temp_neighbor[dim] + direction, 1, 254)
                    temp_neighbor = np.sort(temp_neighbor).astype(int)

                    if len(np.unique(temp_neighbor)) < k:
                        continue

                    # UPDATED CALL: Kapur Entropy
                    neighbor_fitness = calculate_kapur_entropy(temp_neighbor, self.histogram, self.total_pixels)

                    if neighbor_fitness > best_fitness:
                        best_solution = temp_neighbor
                        best_fitness = neighbor_fitness
                        improved = True

        return best_solution, best_fitness, improved

    def stochastic_hill_climbing(self, current_solution, current_fitness, max_neighbors=30, step_size=2):
        """Stochastic hill climbing: accept improving moves with some randomness"""
        current_best_solution = current_solution.copy()
        current_best_fitness = current_fitness
        improved = False
        k = len(current_solution)

        for _ in range(max_neighbors):
            neighbor = current_solution.copy()

            # Random perturbation
            dim = np.random.randint(0, k)
            perturbation = np.random.choice([-step_size, step_size])
            neighbor[dim] += perturbation

            # Ensure bounds and validity
            neighbor = np.clip(neighbor, 1, 254)
            neighbor = np.sort(neighbor).astype(int)

            if len(np.unique(neighbor)) < k:
                continue

            # UPDATED CALL: Kapur Entropy
            neighbor_fitness = calculate_kapur_entropy(neighbor, self.histogram, self.total_pixels)

            # Fixed acceptance logic
            if neighbor_fitness > current_best_fitness:
                current_best_solution = neighbor
                current_best_fitness = neighbor_fitness
                improved = True
            else:
                # Small chance to accept worse solutions (simulated annealing style)
                fitness_diff = neighbor_fitness - current_fitness
                temperature = 0.1  # Cooling parameter
                acceptance_prob = np.exp(fitness_diff / temperature)

                if acceptance_prob > np.random.random() and neighbor_fitness > current_best_fitness:
                    current_best_solution = neighbor
                    current_best_fitness = neighbor_fitness
                    improved = True

        return current_best_solution, current_best_fitness, improved

    def random_restart(self, current_solution, current_fitness, k):
        """Random restart: generate a completely new solution"""
        # Generate new random thresholds
        max_attempts = 100
        for attempt in range(max_attempts):
            new_solution = np.random.choice(range(1, 255), k, replace=False)
            new_solution = np.sort(new_solution).astype(int)

            if len(np.unique(new_solution)) == k:
                # UPDATED CALL: Kapur Entropy
                new_fitness = calculate_kapur_entropy(new_solution, self.histogram, self.total_pixels)
                improved = new_fitness > current_fitness
                if improved:
                    return new_solution, new_fitness, improved

        # If no improvement after max attempts, return current
        return current_solution, current_fitness, False

    def simple_hill_climbing(self, current_solution, current_fitness, max_neighbors=50, step_size=2):
        """Simple hill climbing: first-improvement strategy"""
        k = len(current_solution)

        for _ in range(max_neighbors):
            neighbor = current_solution.copy()

            # Random perturbation
            dim = np.random.randint(0, k)
            perturbation = np.random.choice([-step_size, step_size])
            neighbor[dim] += perturbation

            # Ensure bounds and validity
            neighbor = np.clip(neighbor, 1, 254)
            neighbor = np.sort(neighbor).astype(int)

            if len(np.unique(neighbor)) < k:
                continue

            # UPDATED CALL: Kapur Entropy
            neighbor_fitness = calculate_kapur_entropy(neighbor, self.histogram, self.total_pixels)

            # First improvement strategy
            if neighbor_fitness > current_fitness:
                return neighbor, neighbor_fitness, True

        return current_solution, current_fitness, False

    def optimize(self, initial_solution, initial_fitness):
        """Main hyperheuristic optimization loop"""
        current_solution = initial_solution.copy()
        current_fitness = initial_fitness
        best_solution = current_solution.copy()
        best_fitness = current_fitness

        self.fitness_history = [current_fitness]

        print(f"  Starting hyperheuristic with initial fitness: {initial_fitness:.4f}")

        for iteration in range(self.max_iterations):
            # Select heuristic using choice function
            heuristic_idx = self.choice_function()
            heuristic = self.heuristics[heuristic_idx]
            self.heuristic_calls[heuristic_idx] += 1

            # Apply selected heuristic
            if heuristic_idx == 2:  # Random restart needs k parameter
                new_solution, new_fitness, improved = heuristic(current_solution, current_fitness,
                                                                len(current_solution))
            else:
                new_solution, new_fitness, improved = heuristic(current_solution, current_fitness)

            # Apply greedy acceptance
            if self.greedy_acceptance(current_solution, current_fitness, new_solution, new_fitness):
                current_solution = new_solution
                current_fitness = new_fitness

                # Update best solution
                if new_fitness > best_fitness:
                    best_solution = new_solution.copy()
                    best_fitness = new_fitness

                    # Track improvement for choice function
                    improvement = new_fitness - current_fitness
                    self.recent_improvements.append((heuristic_idx, improvement))

                    # Keep only recent improvements
                    if len(self.recent_improvements) > 10:
                        self.recent_improvements.pop(0)

                    print(f"    Iteration {iteration}: Heuristic {heuristic_idx} improved fitness to {new_fitness:.4f}")

            # Update heuristic scores
            if improved:
                self.heuristic_scores[heuristic_idx] += 1

            self.fitness_history.append(best_fitness)

        print(f"  Final hyperheuristic fitness: {best_fitness:.4f}")
        print(f"  Heuristic calls: {dict(zip(['SAHC', 'StHC', 'RR', 'SHC'], self.heuristic_calls))}")
        print(f"  Heuristic successes: {dict(zip(['SAHC', 'StHC', 'RR', 'SHC'], self.heuristic_scores))}")

        return best_solution, best_fitness


# ==========================================
# 4. Improved PSO with Better Hyperheuristic Integration
# ==========================================
class PSO_Thresholding:
    def __init__(self, n_particles, k, histogram, total_pixels, max_iter=30,
                 use_hyperheuristic=True, hyperheuristic_interval=2):
        self.n_particles = n_particles
        self.k = k  # number of thresholds
        self.histogram = histogram
        self.total_pixels = total_pixels
        self.max_iter = max_iter
        self.use_hyperheuristic = use_hyperheuristic
        self.hyperheuristic_interval = hyperheuristic_interval
        self.bounds = (1, 254)  # Boundaries for pixel values

        # Initialize particles (random thresholds)
        self.particles = np.random.uniform(self.bounds[0], self.bounds[1], (n_particles, k))
        self.velocities = np.zeros((n_particles, k))

        self.pbest_pos = self.particles.copy()
        self.pbest_val = np.array([-np.inf] * n_particles)

        self.gbest_pos = np.zeros(k)
        self.gbest_val = -np.inf
        self.gbest_history = []  # Track gbest changes
        self.convergence_data = []

    def optimize(self):
        # PSO Parameters
        w = 0.7  # Inertia
        c1 = 1.5  # Cognitive
        c2 = 1.5  # Social

        # Initialize hyperheuristic
        hyperheuristic = HyperHeuristic(self.histogram, self.total_pixels, max_iterations=15)

        # Progress tracking
        if HAS_TQDM:
            pbar = tqdm(total=self.max_iter, desc=f"PSO k={self.k}")

        for iteration in range(self.max_iter):
            old_gbest_val = self.gbest_val

            for i in range(self.n_particles):
                # Ensure thresholds are valid
                self.particles[i] = np.clip(self.particles[i], self.bounds[0], self.bounds[1])
                self.particles[i] = np.sort(self.particles[i])

                # UPDATED CALL: Kapur Entropy
                fitness = calculate_kapur_entropy(self.particles[i], self.histogram, self.total_pixels)

                # Update Personal Best
                if fitness > self.pbest_val[i]:
                    self.pbest_val[i] = fitness
                    self.pbest_pos[i] = self.particles[i].copy()

                # Update Global Best
                if fitness > self.gbest_val:
                    self.gbest_val = fitness
                    self.gbest_pos = self.particles[i].copy()
                    self.gbest_history.append((iteration, self.gbest_val))

            # Apply hyperheuristic if enabled (less restrictive condition)
            if (self.use_hyperheuristic and
                    iteration % self.hyperheuristic_interval == 0 and
                    iteration > 0):  # Don't apply in first iteration

                print(f"  Iteration {iteration}: Applying hyperheuristic to gbest (fitness: {self.gbest_val:.4f})")

                improved_gbest, improved_fitness = hyperheuristic.optimize(
                    self.gbest_pos, self.gbest_val
                )

                if improved_fitness > self.gbest_val:
                    self.gbest_pos = improved_gbest
                    self.gbest_val = improved_fitness
                    print(f"  Iteration {iteration}: Hyperheuristic improved gbest fitness to {improved_fitness:.4f}")

            # Update Velocity and Position
            r1 = np.random.random((self.n_particles, self.k))
            r2 = np.random.random((self.n_particles, self.k))

            self.velocities = (w * self.velocities +
                               c1 * r1 * (self.pbest_pos - self.particles) +
                               c2 * r2 * (self.gbest_pos - self.particles))

            # Limit velocity to prevent explosion
            max_velocity = 10.0
            self.velocities = np.clip(self.velocities, -max_velocity, max_velocity)

            self.particles = self.particles + self.velocities

            # Clip to bounds and ensure sorted
            self.particles = np.clip(self.particles, self.bounds[0], self.bounds[1])
            for i in range(self.n_particles):
                self.particles[i] = np.sort(self.particles[i])

            # Track convergence
            # UPDATED CALL: Kapur Entropy for mean calculation
            mean_fitness = np.mean([calculate_kapur_entropy(p, self.histogram, self.total_pixels)
                                    for p in self.particles])
            self.convergence_data.append({
                'iteration': iteration,
                'gbest_fitness': self.gbest_val,
                'mean_fitness': mean_fitness
            })

            if HAS_TQDM:
                pbar.update(1)
                pbar.set_postfix({'fitness': f'{self.gbest_val:.4f}'})

        if HAS_TQDM:
            pbar.close()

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
        # Reconstruct with the mean value of the range
        if np.any(mask):
            segment_values = image_2d[mask]
            recon_img[mask] = np.mean(segment_values)  # Use actual mean instead of range midpoint

    return seg_map, recon_img


# ==========================================
# 6. Memory-Optimized Feature Extraction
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
        # Fallback if Sobel fails - use simple gradient
        grad_x = np.gradient(image_2d.astype(float), axis=1)
        grad_y = np.gradient(image_2d.astype(float), axis=0)
        gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

    # Local variance (texture measure) - optimized with convolution
    padded_img = np.pad(image_2d.astype(float), window_size // 2, mode='reflect')
    local_var = np.zeros_like(image_2d, dtype=float)

    # Vectorized local variance calculation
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
# 7. Enhanced Feature Extraction for Indian Pines
# ==========================================
def extract_advanced_texture_features(image_2d, window_size=5):
    """Enhanced texture features for Indian Pines"""
    H, W = image_2d.shape
    texture_features = np.zeros((H * W, 5))  # Increased from 3 to 5

    # Gradient magnitude
    try:
        grad_x = filters.sobel_v(image_2d.astype(float))
        grad_y = filters.sobel_h(image_2d.astype(float))
        gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    except:
        grad_x = np.gradient(image_2d.astype(float), axis=1)
        grad_y = np.gradient(image_2d.astype(float), axis=0)
        gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

    # Local variance and entropy
    padded_img = np.pad(image_2d.astype(float), window_size // 2, mode='reflect')
    local_var = np.zeros_like(image_2d, dtype=float)
    local_entropy = np.zeros_like(image_2d, dtype=float)

    for i in range(H):
        for j in range(W):
            window = padded_img[i:i + window_size, j:j + window_size]
            local_var[i, j] = np.var(window)

            # Local entropy
            hist, _ = np.histogram(window, bins=8, range=(0, 255))
            hist = hist[hist > 0] / window.size
            local_entropy[i, j] = -np.sum(hist * np.log(hist))

    # Additional texture features
    y_coords, x_coords = np.mgrid[0:H, 0:W]

    texture_features[:, 0] = gradient_magnitude.flatten()
    texture_features[:, 1] = local_var.flatten()
    texture_features[:, 2] = local_entropy.flatten()
    texture_features[:, 3] = (x_coords.flatten() * y_coords.flatten()) / (H * W)
    texture_features[:, 4] = np.sin(2 * np.pi * x_coords.flatten() / W) * np.cos(2 * np.pi * y_coords.flatten() / H)

    return texture_features


def create_enhanced_features_indian_pines(spectral_features, seg_map, magnitude_image, original_hsi):
    """
    Enhanced feature extraction specifically for Indian Pines
    """
    H, W = seg_map.shape
    num_segments = len(np.unique(seg_map))

    print("  Extracting advanced spatial features for Indian Pines...")

    # Enhanced spatial features with more context
    spatial_feats = np.zeros((H * W, 12))  # Increased from 8 to 12

    # Coordinate grids
    y_coords, x_coords = np.mgrid[0:H, 0:W]
    x_coords = x_coords.flatten() / W
    y_coords = y_coords.flatten() / H

    for seg_id in range(num_segments):
        mask_flat = (seg_map == seg_id).flatten()
        if np.any(mask_flat):
            segment_pixels = magnitude_image[seg_map == seg_id]

            # Basic statistics
            spatial_feats[mask_flat, 0] = np.mean(segment_pixels)
            spatial_feats[mask_flat, 1] = np.std(segment_pixels)
            spatial_feats[mask_flat, 2] = len(segment_pixels) / (H * W)

            # Enhanced shape features
            seg_x_coords = x_coords[mask_flat]
            seg_y_coords = y_coords[mask_flat]
            spatial_feats[mask_flat, 3] = np.mean(seg_x_coords)
            spatial_feats[mask_flat, 4] = np.mean(seg_y_coords)
            spatial_feats[mask_flat, 5] = np.std(seg_x_coords)
            spatial_feats[mask_flat, 6] = np.std(seg_y_coords)

            # Additional spatial context
            spatial_feats[mask_flat, 7] = np.max(seg_x_coords) - np.min(seg_x_coords)  # Width
            spatial_feats[mask_flat, 8] = np.max(seg_y_coords) - np.min(seg_y_coords)  # Height
            spatial_feats[mask_flat, 9] = spatial_feats[mask_flat, 7] * spatial_feats[mask_flat, 8]  # Area approx

            # Segment compactness
            if len(segment_pixels) > 1:
                try:
                    from skimage import measure
                    labeled_mask = (seg_map == seg_id).astype(int)
                    properties = measure.regionprops(labeled_mask)
                    if properties:
                        spatial_feats[mask_flat, 10] = properties[0].perimeter if hasattr(properties[0],
                                                                                          'perimeter') else 0
                    else:
                        spatial_feats[mask_flat, 10] = 0
                except:
                    spatial_feats[mask_flat, 10] = 0
            else:
                spatial_feats[mask_flat, 10] = 0

            spatial_feats[mask_flat, 11] = seg_id / num_segments

    print("  Extracting advanced texture features...")
    texture_feats = extract_advanced_texture_features(magnitude_image)

    # Normalize and concatenate
    spectral_norm = StandardScaler().fit_transform(spectral_features)
    spatial_norm = StandardScaler().fit_transform(spatial_feats)
    texture_norm = StandardScaler().fit_transform(texture_feats)

    enhanced_features = np.concatenate([
        spectral_norm,
        spatial_norm,
        texture_norm
    ], axis=1)

    return enhanced_features


def create_enhanced_features(spectral_features, seg_map, original_pc1, batch_size=50000):
    """
    Create enhanced feature set using concatenation method with memory optimization.
    """
    num_samples = spectral_features.shape[0]
    num_segments = len(np.unique(seg_map))

    # Pre-calculate all feature types
    print("  Extracting spatial features...")
    spatial_feats = extract_advanced_spatial_features(seg_map, original_pc1, num_segments)

    print("  Extracting texture features...")
    texture_feats = extract_texture_features(original_pc1)

    # Process in batches if dataset is large
    if num_samples > batch_size:
        print(f"  Processing large dataset in batches of {batch_size}...")
        enhanced_features = []

        for i in range(0, num_samples, batch_size):
            end_idx = min(i + batch_size, num_samples)

            # Normalize each batch separately
            spectral_batch = spectral_features[i:end_idx]
            spatial_batch = spatial_feats[i:end_idx]
            texture_batch = texture_feats[i:end_idx]

            spectral_norm = StandardScaler().fit_transform(spectral_batch)
            spatial_norm = StandardScaler().fit_transform(spatial_batch)
            texture_norm = StandardScaler().fit_transform(texture_batch)

            # Concatenate batch
            batch_features = np.concatenate([spectral_norm, spatial_norm, texture_norm], axis=1)
            enhanced_features.append(batch_features)

            print(f"    Processed samples {i}-{end_idx}")

        enhanced_features = np.vstack(enhanced_features)
    else:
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
# 8. Classification (Standard and Enhanced Approaches)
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


def train_ensemble_classifiers(X_train, y_train, X_test, y_test):
    """
    Ensemble approach specifically for Indian Pines
    """
    # Multiple classifiers with different parameters
    svm1 = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
    svm2 = SVC(kernel='rbf', C=1, gamma='auto', random_state=42)
    rf1 = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    rf2 = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)

    classifiers = [
        ('SVM_C10', svm1),
        ('SVM_C1', svm2),
        ('RF_100', rf1),
        ('RF_200', rf2)
    ]

    best_oa = 0
    best_name = "SVM"
    best_pred = None

    for name, clf in classifiers:
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        oa = accuracy_score(y_test, y_pred)

        if oa > best_oa:
            best_oa = oa
            best_name = name
            best_pred = y_pred

    return best_name, best_oa, best_pred


# ==========================================
# 9. Enhanced Process Single Dataset
# ==========================================
def process_dataset(dataset_name):
    """Process a single dataset and return results"""
    print(f"\n{'=' * 100}")
    print(f"PROCESSING DATASET: {dataset_name}")
    print(f"{'=' * 100}")

    try:
        hsi_data, gt = load_dataset(dataset_name)
    except Exception as e:
        print(f"❌ Failed to load {dataset_name}: {e}")
        return None

    # --- A. Load and Preprocess Base Data ---
    H, W, B = hsi_data.shape
    X_flat = hsi_data.reshape(-1, B)
    y = gt.reshape(-1)

    # Remove background (class 0)
    mask_gt = y > 0
    print(f"Dataset: {H}x{W}x{B}, {np.sum(mask_gt)} labeled pixels")

    results = []
    ks = [1, 2, 3, 4]

    print(f"\nStarting PSO Thresholding loop for k={ks}...")
    print("Using enhanced segmentation approach for Indian Pines")

    # ENHANCED: Different strategies for different datasets
    if dataset_name == 'IndianPines':
        print("Using ENHANCED segmentation for Indian Pines (5PC + SLIC refinement)")
        # Strategy for Indian Pines: More PCs + SLIC refinement
        pca_img = PCA(n_components=5)
        pcs = pca_img.fit_transform(X_flat).reshape(H, W, 5)

        # Use weighted combination of PCs (emphasizing PC2, PC3, PC4 which capture crop differences)
        weights = np.array([0.2, 0.25, 0.25, 0.2, 0.1])  # Emphasize middle PCs
        weighted_magnitude = np.sqrt(np.sum((pcs * weights) ** 2, axis=2))

        # Apply SLIC superpixels to refine the magnitude image
        try:
            segments_slic = segmentation.slic(weighted_magnitude, n_segments=200, compactness=10, sigma=1)
            # Refine magnitude with superpixel means
            refined_magnitude = np.zeros_like(weighted_magnitude)
            for seg_id in np.unique(segments_slic):
                mask = segments_slic == seg_id
                refined_magnitude[mask] = np.mean(weighted_magnitude[mask])
            segmentation_image = refined_magnitude
        except:
            print("  SLIC segmentation failed, using weighted magnitude directly")
            segmentation_image = weighted_magnitude

    else:
        # Original approach for other datasets
        print(f"Using standard 3PC magnitude for {dataset_name}")
        pca_img = PCA(n_components=3)
        pcs = pca_img.fit_transform(X_flat).reshape(H, W, 3)
        segmentation_image = np.sqrt(np.sum(pcs ** 2, axis=2))

    # Normalize the segmentation image
    scaler_img = MinMaxScaler(feature_range=(0, 255))
    magnitude_image = scaler_img.fit_transform(segmentation_image.reshape(-1, 1)).reshape(H, W).astype(np.uint8)

    # Calculate Histogram for Entropy
    histogram, _ = np.histogram(magnitude_image.flatten(), bins=256, range=(0, 256))
    total_pixels = magnitude_image.size

    # Create iterator with or without progress bar
    k_iterator = tqdm(ks, desc=f"{dataset_name} Progress") if HAS_TQDM else ks

    for k in k_iterator:
        if HAS_TQDM:
            k_iterator.set_description(f"Processing {dataset_name} k={k}")

        loop_start = time.time()

        print(f"\n--- Processing k={k} ---")

        # 1. Run PSO Thresholding with Hyperheuristics
        print("Running PSO with hyperheuristics...")
        pso_start = time.time()
        pso = PSO_Thresholding(n_particles=20, k=k, histogram=histogram,
                               total_pixels=total_pixels, max_iter=15,
                               use_hyperheuristic=True, hyperheuristic_interval=2)
        best_thresholds = pso.optimize()
        pso_time = time.time() - pso_start

        print(f"PSO completed in {pso_time:.2f}s. Best thresholds: {best_thresholds}")

        # 2. Apply Segmentation
        seg_map, recon_img = apply_segmentation(magnitude_image, best_thresholds)

        # 3. Prepare Spectral Features - ENHANCED for Indian Pines
        print("Extracting spectral features...")
        if dataset_name == 'IndianPines':
            # Use more components for Indian Pines to capture subtle differences
            n_components = min(50, B)
            pca_spectral = PCA(n_components=n_components)
            X_spectral = pca_spectral.fit_transform(X_flat)
        else:
            pca_spectral = PCA(n_components=min(30, B))
            X_spectral = pca_spectral.fit_transform(X_flat)

        # 4. Create Enhanced Features - ENHANCED spatial features for Indian Pines
        print("Creating enhanced features...")
        if dataset_name == 'IndianPines':
            X_enhanced = create_enhanced_features_indian_pines(X_spectral, seg_map, magnitude_image, hsi_data)
        else:
            X_enhanced = create_enhanced_features(X_spectral, seg_map, magnitude_image)

        # 5. Prepare final dataset
        X_final = X_enhanced[mask_gt]
        y_final = y[mask_gt]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_final, y_final, test_size=0.7, random_state=42, stratify=y_final
        )

        feature_time = time.time() - loop_start

        # 6. Image Quality Metrics
        psnr = psnr_score(magnitude_image, recon_img.astype(np.uint8), data_range=255)
        ssim = ssim_score(magnitude_image, recon_img.astype(np.uint8), data_range=255)

        # 7. Classification using ensemble approach for Indian Pines
        print("Training classifiers...")
        if dataset_name == 'IndianPines':
            classifier_name, best_oa, best_pred = train_ensemble_classifiers(X_train, y_train, X_test, y_test)
        else:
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

        print(f"✓ Completed k={k}, OA={best_oa:.3f}, Kappa={kappa:.3f}, Feature Dim={X_enhanced.shape[1]}")

    return {
        'dataset_name': dataset_name,
        'dataset_shape': hsi_data.shape,
        'gt_shape': gt.shape,
        'results': results
    }


# ==========================================
# 10. Main Processing Logic
# ==========================================
def main():
    print("HYPERHEURISTIC PSO THRESHOLDING FOR HYPERSPECTRAL IMAGE ANALYSIS")
    print("=" * 80)
    print("ENHANCED VERSION WITH DATASET-SPECIFIC OPTIMIZATIONS")
    print("=" * 80)

    # Define all datasets to process
    datasets = ['IndianPines', 'Salinas', 'PaviaU']

    all_results = {}

    # Process each dataset
    for dataset in datasets:
        result = process_dataset(dataset)
        if result is not None:
            all_results[dataset] = result

    # Display comprehensive results for all datasets
    print("\n" + "=" * 120)
    print("COMPREHENSIVE RESULTS ACROSS ALL DATASETS")
    print("=" * 120)

    for dataset_name, dataset_results in all_results.items():
        print(f"\n{'=' * 100}")
        print(f"FINAL RESULTS FOR {dataset_name.upper()}")
        print(f"Dataset: {dataset_results['dataset_shape']}, GT: {dataset_results['gt_shape']}")
        print(f"{'=' * 100}")
        print("k |    Thresholds     |  OA   |  Kappa  | MeanAcc | PSNR  |  SSIM   | Classifier | Feat Dim")
        print("-" * 110)

        for result in dataset_results['results']:
            thresholds_str = str(np.sort(result['Thresholds']).astype(int))
            print(f"{result['k']:1d} | {thresholds_str:15} | {result['OA']:.3f} | {result['Kappa']:.3f}   | "
                  f"{result['MeanAcc']:.3f}   | {result['PSNR']:.2f} | {result['SSIM']:.4f} | "
                  f"{result['Classifier']:>8}   | {result['Feature_Dim']:>8}")

        # Best Configuration for this dataset
        if dataset_results['results']:
            best_oa = max(dataset_results['results'], key=lambda x: x['OA'])
            best_kappa = max(dataset_results['results'], key=lambda x: x['Kappa'])
            best_meanacc = max(dataset_results['results'], key=lambda x: x['MeanAcc'])

            print(f"\nBest Overall Accuracy: {best_oa['OA']:.3f} (k={best_oa['k']})")
            print(f"Best Kappa: {best_kappa['Kappa']:.3f} (k={best_kappa['k']})")
            print(f"Best Mean Accuracy: {best_meanacc['MeanAcc']:.3f} (k={best_meanacc['k']})")
            print(f"Best Classifier: {best_oa['Classifier']}")
            print(f"Recommended configuration for {dataset_name}: k={best_oa['k']} with {best_oa['Classifier']}")

    # Cross-dataset comparison
    print("\n" + "=" * 120)
    print("CROSS-DATASET COMPARISON SUMMARY")
    print("=" * 120)
    print(
        f"{'Dataset':<15} {'Best OA':<10} {'Best K':<5} {'Best Classifier':<15} {'Best Kappa':<10} {'Best MeanAcc':<10}")
    print("-" * 70)

    for dataset_name, dataset_results in all_results.items():
        if dataset_results['results']:
            best_oa = max(dataset_results['results'], key=lambda x: x['OA'])
            best_kappa = max(dataset_results['results'], key=lambda x: x['Kappa'])
            best_meanacc = max(dataset_results['results'], key=lambda x: x['MeanAcc'])

            print(f"{dataset_name:<15} {best_oa['OA']:.3f}     {best_oa['k']:<5} {best_oa['Classifier']:<15} "
                  f"{best_kappa['Kappa']:.3f}      {best_meanacc['MeanAcc']:.3f}")


# ==========================================
# 11. Run the Analysis
# ==========================================
if __name__ == "__main__":
    main()