#Hierarchical clustering
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
X, y = make_blobs(n_samples=200, centers=3, random_state=42)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = AgglomerativeClustering(n_clusters=3)
labels = model.fit_predict(X_scaled)
score = silhouette_score(X_scaled, labels)
print("Silhouette Score:", score)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels)
plt.title("Hierarchical Clustering Result")
plt.show()
