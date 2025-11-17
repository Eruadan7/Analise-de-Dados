import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# === CARREGAR DADOS ===
dados = np.load("dataFrame_protein(BO).npz", allow_pickle=True)
vetores = dados["vetores_pca"]
nomes = dados["nomes"]
classes = dados["classes"]

print("Shape dos vetores:", vetores.shape)

# === TESTAR VÁRIOS K ===
ks = [6000]
sil_scores = []

for k in ks:
    print(f"\nTreinando KMeans com k={k} ...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(vetores)
    
    sil = silhouette_score(vetores, labels)
    sil_scores.append(sil)
    
    print(f"Silhouette Score (k={k}): {sil:.4f}")
    print("Distribuição dos clusters:", np.bincount(labels))

# === VISUALIZAR RESULTADOS ===
plt.plot(ks, sil_scores, marker='o')
plt.title("Silhouette Score por número de clusters (k)")
plt.xlabel("Número de Clusters (k)")
plt.ylabel("Silhouette Score")
plt.grid(True)
plt.show()

# === ESCOLHER UM K E VER EXEMPLOS ===
k_otimo = ks[np.argmax(sil_scores)]
print(f"\nMelhor k encontrado: {k_otimo}")

kmeans_final = KMeans(n_clusters=k_otimo, random_state=42, n_init="auto")
labels_final = kmeans_final.fit_predict(vetores)

print("Primeiros 10 rótulos:", labels_final[:10])
print("Clusters criados:", len(set(labels_final)))
