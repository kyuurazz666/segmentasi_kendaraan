import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


# LOAD DATASET

df = pd.read_csv("kendaraan.csv")

# Drop kolom non-numerik jika ada
if 'car_name' in df.columns:
    df = df.drop(columns=['car_name'])


# DATA CLEANING


X = df.select_dtypes(include=[np.number])


X = X.fillna(X.mean())


# FEATURE SCALING

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ELBOW METHOD

WCSS = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    WCSS.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, WCSS, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow Method - Vehicle Clustering")
plt.grid(True)
plt.savefig("static/elbow.png")
plt.close()


# FINAL K-MEANS

optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters


# PCA VISUALIZATION

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette="bright")
plt.title("Vehicle Clusters (PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(title="Cluster")
plt.savefig("static/pca.png")
plt.close()


# CLUSTER PROFILING

cluster_profile = df.groupby("Cluster").mean(numeric_only=True)


plt.figure(figsize=(14, 6))
sns.heatmap(cluster_profile.T, annot=True, cmap="YlGnBu")
plt.title("Cluster Profiling - Vehicle Data")
plt.savefig("static/heatmap.png")
plt.close()

print("Model & visualizations generated successfully")


# CLUSTER PROFILES - KEY FEATURES


# Pastikan hanya fitur yang benar-benar ada di dataset
key_features = ['mpg', 'co2_emissions', 'horsepower', 'weight']

key_features = [f for f in key_features if f in cluster_profile.columns]

plt.figure(figsize=(12, 6))
cluster_profile[key_features].plot(
    kind='bar',
    figsize=(12, 6)
)

plt.title("Cluster Profiles for Key Vehicle Features", fontsize=14)
plt.xlabel("Cluster")
plt.ylabel("Mean Value")
plt.xticks(rotation=0)
plt.legend(title="Features")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig("static/key_features.png")
plt.close()
