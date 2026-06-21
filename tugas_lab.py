

print("="*70)
print("SOAL 1: CLUSTERING DENGAN GMM & EM ALGORITHM")
print("="*70)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# Generate data menggunakan make_blobs
X, y_true = make_blobs(n_samples=300, centers=3, random_state=42, cluster_std=1.5)

# Inisialisasi model
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
gmm = GaussianMixture(n_components=3, random_state=42)

# Fit model
kmeans_labels = kmeans.fit_predict(X)
gmm_labels = gmm.fit_predict(X)

# Visualisasi perbandingan
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Plot data asli
axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', edgecolors='k', s=50)
axes[0].set_title('Data Asli (Ground Truth)')
axes[0].set_xlabel('Fitur 1')
axes[0].set_ylabel('Fitur 2')

# Plot KMeans
axes[1].scatter(X[:, 0], X[:, 1], c=kmeans_labels, cmap='viridis', edgecolors='k', s=50)
axes[1].scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
                c='red', marker='X', s=200, edgecolors='black', label='Centroids')
axes[1].set_title('KMeans Clustering')
axes[1].set_xlabel('Fitur 1')
axes[1].set_ylabel('Fitur 2')
axes[1].legend()

# Plot GMM
axes[2].scatter(X[:, 0], X[:, 1], c=gmm_labels, cmap='viridis', edgecolors='k', s=50)
axes[2].scatter(gmm.means_[:, 0], gmm.means_[:, 1],
                c='red', marker='X', s=200, edgecolors='black', label='Means')
axes[2].set_title('GMM (EM Algorithm) Clustering')
axes[2].set_xlabel('Fitur 1')
axes[2].set_ylabel('Fitur 2')
axes[2].legend()

plt.tight_layout()
plt.show()

print("\n--- Penjelasan Keunggulan GMM dibandingkan KMeans ---")
print("""
1. PENDEKATAN PROBABILISTIK:
   - KMeans menggunakan pendekatan hard assignment, setiap data point hanya
     dimiliki oleh satu cluster (membership biner: 0 atau 1).
   - GMM menggunakan soft assignment melalui probabilitas (posterior). Setiap
     data point memiliki probabilitas terhadap SEMUA cluster, sehingga lebih
     fleksibel dalam menangani data di boundary antar cluster.

2. BENTUK CLUSTER:
   - KMeans mengasumsikan cluster berbentuk spherical (bola) dan berukuran sama.
     Ini karena KMeans minimalkan jarak Euclidean ke centroid.
   - GMM mengasumsikan cluster berbentuk Gaussian (elliptical). GMM dapat
     menangkap cluster dengan variansi berbeda, orientasi berbeda, dan ukuran
     berbeda karena memiliki parameter covariance matrix.

3. EM ALGORITHM:
   - GMM menggunakan Expectation-Maximization (EM) untuk iteratif memperbarui
     parameter (mean, covariance, mixing coefficients) hingga konvergen.
   - EM Algorithm menangani missing data dan uncertainty dengan lebih baik.

4. KEMAMPUAN MENANGANI OVERLAP:
   - KMeans sulit menangani cluster yang saling overlap.
   - GMM secara natural menangani overlap karena memberikan probabilitas
     keanggotaan untuk setiap cluster.
""")


# ==============================================================================
# SOAL 2 – Optimasi Fungsi Sphere menggunakan Genetic Algorithm (GA)
# Bobot: 30 poin
# ==============================================================================

print("\n" + "="*70)
print("SOAL 2: OPTIMASI FUNGSI SPHERE MENGGUNAKAN GENETIC ALGORITHM")
print("="*70)

import random

# Parameter GA
DIMENSION = 5
POP_SIZE = 50
GENERATIONS = 50
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
BOUNDS = (-5.0, 5.0)

# Fungsi Sphere: f(x) = sum(x_i^2)
def sphere_function(x):
    return sum(xi**2 for xi in x)

# Inisialisasi populasi
def init_population(pop_size, dim, bounds):
    return [[random.uniform(bounds[0], bounds[1]) for _ in range(dim)] for _ in range(pop_size)]

# Seleksi turnamen
def tournament_selection(population, fitnesses, k=3):
    selected = random.sample(list(zip(population, fitnesses)), k)
    selected.sort(key=lambda x: x[1])
    return selected[0][0]

# Crossover (single-point)
def crossover(parent1, parent2, rate):
    if random.random() < rate:
        point = random.randint(1, len(parent1) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    return parent1[:], parent2[:]

# Mutasi (Gaussian noise)
def mutate(individual, rate, bounds):
    for i in range(len(individual)):
        if random.random() < rate:
            noise = random.gauss(0, 0.5)
            individual[i] += noise
            individual[i] = max(bounds[0], min(bounds[1], individual[i]))
    return individual

# Algoritma Genetika Utama
population = init_population(POP_SIZE, DIMENSION, BOUNDS)
best_fitness_history = []
avg_fitness_history = []
generation_found = None

for gen in range(GENERATIONS):
    fitnesses = [sphere_function(ind) for ind in population]
    best_fitness = min(fitnesses)
    avg_fitness = sum(fitnesses) / len(fitnesses)
    best_fitness_history.append(best_fitness)
    avg_fitness_history.append(avg_fitness)

    if best_fitness < 1e-6 and generation_found is None:
        generation_found = gen + 1

    # Buat populasi baru
    new_population = []
    while len(new_population) < POP_SIZE:
        p1 = tournament_selection(population, fitnesses)
        p2 = tournament_selection(population, fitnesses)
        c1, c2 = crossover(p1, p2, CROSSOVER_RATE)
        c1 = mutate(c1, MUTATION_RATE, BOUNDS)
        c2 = mutate(c2, MUTATION_RATE, BOUNDS)
        new_population.append(c1)
        if len(new_population) < POP_SIZE:
            new_population.append(c2)

    population = new_population

# Hasil akhir
final_fitnesses = [sphere_function(ind) for ind in population]
best_idx = final_fitnesses.index(min(final_fitnesses))
best_individual = population[best_idx]
best_value = final_fitnesses[best_idx]

print(f"\n>>> HASIL OPTIMASI GA <<<")
print(f"Nilai minimum ditemukan : {best_value:.10f}")
print(f"Solusi terbaik (x)      : {[round(xi, 6) for xi in best_individual]}")
if generation_found:
    print(f"Konvergen ke nilai ~0   : Generasi ke-{generation_found}")
else:
    print(f"Belum konvergen ke 0 tepat, minimum terbaik di generasi ke-{GENERATIONS}")

# Visualisasi konvergensi
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(range(1, GENERATIONS+1), best_fitness_history, 'b-', label='Best Fitness')
axes[0].plot(range(1, GENERATIONS+1), avg_fitness_history, 'r--', alpha=0.7, label='Average Fitness')
axes[0].set_xlabel('Generasi')
axes[0].set_ylabel('Fitness (Sphere Value)')
axes[0].set_title('Konvergensi Genetic Algorithm')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Visualisasi fitness akhir populasi
axes[1].bar(range(POP_SIZE), sorted(final_fitnesses), color='steelblue')
axes[1].set_xlabel('Individu (diurutkan)')
axes[1].set_ylabel('Fitness')
axes[1].set_title(f'Fitness Populasi Akhir (Gen {GENERATIONS})')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

print("\n--- Mengapa GA Cocok untuk Fungsi Non-Differentiable? ---")
print("""
1. TANPA GRADIENT:
   - GA tidak memerlukan informasi turunan (gradient) sama sekali.
   - Algoritma berbasis gradient (seperti Gradient Descent) memerlukan fungsi
     yang differentiable untuk menghitung arah penurunan tercepat.
   - Fungsi Sphere memang differentiable, namun GA tetap efektif dan dapat
     diterapkan pada fungsi non-differentiable (e.g., fungsi dengan diskontinuitas,
     fungsi step, fungsi dengan banyak local minimum yang tajam).

2. GLOBAL SEARCH:
   - GA melakukan pencarian global melalui populasi yang tersebar di seluruh
     ruang pencarian (search space), sehingga tidak mudah terjebak di local minimum.
   - Operator crossover dan mutation menjaga diversitas populasi.

3. ROBUST:
   - GA robust terhadap noise, multimodalitas, dan constraint.
   - Cocok untuk masalah optimasi black-box di mana formula matematis tidak
     diketahui secara eksplisit atau tidak dapat diturunkan.
""")


# ==============================================================================
# SOAL 3 – Visualisasi Multivariat dengan PCA & Parallel Coordinates
# Bobot: 30 poin
# ==============================================================================

print("\n" + "="*70)
print("SOAL 3: VISUALISASI MULTIVARIAT DENGAN PCA & PARALLEL COORDINATES")
print("="*70)

from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
from pandas.plotting import parallel_coordinates

# Load dataset Iris
iris = load_iris()
X_iris = iris.data
y_iris = iris.target
target_names = iris.target_names
feature_names = iris.feature_names

print(f"\nDimensi dataset Iris: {X_iris.shape}")
print(f"Kelas: {list(target_names)}")
print(f"Fitur: {feature_names}")

# Standardisasi sebelum PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_iris)

# PCA ke 2 dimensi
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"\nExplained Variance Ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.4f}")

# Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = ['#e74c3c', '#2ecc71', '#3498db']

# --- Scatter Plot PCA ---
for i, target_name in enumerate(target_names):
    axes[0].scatter(X_pca[y_iris == i, 0], X_pca[y_iris == i, 1],
                    c=colors[i], label=target_name, edgecolors='k', s=60, alpha=0.8)
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
axes[0].set_title('PCA: Iris Dataset (2D Projection)')
axes[0].legend(title='Kelas')
axes[0].grid(True, alpha=0.3)

# --- Parallel Coordinates Plot ---
df_iris = pd.DataFrame(X_iris, columns=feature_names)
df_iris['class'] = [target_names[i] for i in y_iris]

parallel_coordinates(df_iris, 'class', color=colors, ax=axes[1], alpha=0.6)
axes[1].set_title('Parallel Coordinates: Iris Dataset')
axes[1].set_xlabel('Fitur')
axes[1].set_ylabel('Nilai')
axes[1].legend(title='Kelas', loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n--- Analisis Pola dan Manfaat Visualisasi ---")
print("""
1. SCATTER PLOT PCA:
   - Setosa (merah) terpisah sangat jauh dari dua kelas lainnya di sepanjang PC1.
     Ini menunjukkan Setosa sangat distinct secara morfologi.
   - Versicolor (hijau) dan Virginica (biru) memiliki overlap di area tengah,
     menunjukkan kemiripan karakteristik antar kedua kelas tersebut.
   - PC1 menjelaskan ~73% variansi, artinya sebagian besar perbedaan antar kelas
     terletak pada arah PC1 (kombinasi linear panjang sepal/petal).
   - PC2 menjelankan ~23% variansi, membantu memisahkan Versicolor dan Virginica.

2. PARALLEL COORDINATES PLOT:
   - Setosa memiliki nilai petal length dan petal width yang JAUH lebih kecil
     dibanding dua kelas lainnya (garis merah berkumpul di bawah).
   - Versicolor dan Virginica memiliki pola yang mirip, namun Virginica cenderung
     memiliki nilai lebih tinggi pada petal length dan petal width.
   - Sepal width justru menunjukkan pola terbalik: Setosa memiliki sepal width
     lebih besar, sementara Virginica lebih kecil.
   - Pola ini menunjukkan bahwa petal measurements lebih informatif untuk
     klasifikasi dibanding sepal measurements.

3. MANFAAT TEKNIK VISUALISASI:
   - PCA: Membantu memahami struktur global data, outlier, dan separability antar
     kelas dalam ruang dimensi rendah. Sangat berguna untuk preprocessing dan
     eksplorasi sebelum modeling.
   - Parallel Coordinates: Mempertahankan informasi dari SEMUA fitur asli,
     sehingga kita bisa melihat pola per fitur dan interaksinya. Berguna untuk
     memahami fitur mana yang paling discriminative.
   - Kombinasi keduanya memberikan pemahaman komprehensif: PCA untuk struktur
     global, Parallel Coordinates untuk detail per fitur.
""")

print("\n" + "="*70)
print("SELESAI - Semua soal telah diimplementasikan dan divisualisasikan.")
print("="*70)
