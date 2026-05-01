#K-Means Clustering – Elbow Method and Silhouette Score
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

X = np.array([
    [1, 2], [1.5, 1.8], [5, 8], [8, 8],
    [1, 0.6], [9, 11], [8, 2], [10, 2], [9, 3]
])

inertia = []
silhouette_avg = []

k_range = range(2, 6)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=0, n_init='auto').fit(X)
    inertia.append(kmeans.inertia_)
    silhouette_avg.append(silhouette_score(X, kmeans.labels_))

print("Best Silhouette Score:", max(silhouette_avg))
