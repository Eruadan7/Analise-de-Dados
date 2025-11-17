import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

dados = np.load("dataFrame_protein(BO).npz", allow_pickle=True)  # allow_pickle=True para arrays de strings

# Ver as chaves
print(dados.files)

# Acessar os arrays
nomes = dados['nomes']
classes = dados['classes']
vetores = dados['vetores_pca']

print("Primeiros nomes:", nomes[:5])
print("Primeiras classes:", classes[:5])
print("Shape dos vetores:", vetores.shape)

print("Variância por componente:", np.var(vetores, axis=0)[:10])
print("Variância total:", np.var(vetores))

# # Rodar KMeans

