import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, silhouette_score
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

# === CARREGAR DADOS ===
dados = np.load("dataFrame_protein(BO).npz", allow_pickle=True)
vetores = dados["vetores_pca"]
nomes = dados["nomes"]
classes = dados["classes"]

print(f"Numero real de classes: {len(np.unique(classes))}")

# Convertendo classes reais para inteiros
classes_unicas = np.unique(classes)
classe_para_int = {c: i for i, c in enumerate(classes_unicas)}
classes_int = np.array([classe_para_int[c] for c in classes])

# Número de clusters igual ao número de classes reais
k = len(np.unique(classes))

# === KMEANS ===
kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
clusters = kmeans.fit_predict(vetores)


total_clusters_validos = 0

print("Clusters gerados pelo K-Means (contagem por cluster):")
for i in range(k):
    count = np.sum(clusters == i)
    if count > 1:
        print(f"Cluster {i}: {count} pontos")
        total_clusters_validos += 1

print(f"Total de clusters com mais de 1 ponto: {total_clusters_validos}")

# === GRAFICO DOS PONTOS (PCA 2D) + CORES POR CLUSTER ===
plt.figure(figsize=(7, 7))
plt.scatter(vetores[:, 0], vetores[:, 1], c=clusters)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Distribuição dos pontos após K-Means (cores = clusters)")
plt.show()

# === CALCULAR SILHOUETTE (não supervisionado) ===
sil_score = silhouette_score(vetores, clusters)

# === ALINHAR CLUSTERS AOS RÓTULOS ===
# === MATRIZ DE CONTAGEM ===
C = np.zeros((k, k), dtype=int)
for c_true, c_pred in zip(classes_int, clusters):
    C[c_true, c_pred] += 1

# Hungarian algorithm
row_ind, col_ind = linear_sum_assignment(C.max() - C)

# Criar mapa cluster→classe
mapping = {pred: true for pred, true in zip(col_ind, row_ind)}

# Aplicar mapeamento
clusters_alinhados = np.array([mapping[c] for c in clusters])

# === CALCULAR F1 (supervisionado) ===
f1 = f1_score(classes_int, clusters_alinhados, average="macro")

print("Silhouette:", sil_score)
print("F1-score (macro):", f1)
