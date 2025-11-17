## TRATAMENTO COM PCA E 26 AMINOÁCIDOS
from Bio import SeqIO
import re
import numpy as np
from sklearn.decomposition import IncrementalPCA
import pickle

nomes = []
classes = []

# Aminoácidos e mapeamento
aminoacidos = "ACDEFGHIKLMNPQRSTVWYBXZJUO"
mapa_aa = {aa: i for i, aa in enumerate(aminoacidos)}
tam = len(aminoacidos) ** 2

# Função para criar matriz 400x400
def criar_matriz_kmer(sequencia, k=5):
    alpha = len(aminoacidos)
    matriz = np.zeros((tam, tam), dtype=np.uint8)
    for i in range(len(sequencia) - k + 1):
        janela = sequencia[i:i+k]
        try:
            idx1 = mapa_aa[janela[0]] * alpha + mapa_aa[janela[1]]
            idx2 = mapa_aa[janela[3]] * alpha + mapa_aa[janela[4]]
            matriz[idx1, idx2] = 1
        except KeyError:
            continue
    return matriz

arquivo_fasta = "astral_sequences.fa"
total_proteinas = sum(1 for _ in SeqIO.parse(arquivo_fasta, "fasta"))



# Inicializar IncrementalPCA
n_componentes = 300
batch_size = 500  # deve ser >= n_componentes
ipca = IncrementalPCA(n_components=n_componentes, batch_size=batch_size)

# 1️⃣ Fase de treino incremental (partial_fit)
batch = []
n_proteinas = 0

for record in SeqIO.parse(arquivo_fasta, "fasta"):
    # nomes e clases:
    header = record.description
    nomes.append(record.id)  # nome da proteína (ex: d1a0pa_)
    
    # extrair a classe (ex: 'a.1.1.2' ou algo similar)
    match = re.search(r'([a-z]\.\d+\.\d+\.\d+)', header)
    if match:
        classes.append(match.group(1))
    else:
        classes.append(None)
    # matriz de coocorrencia:
    seq = str(record.seq).upper()
    matriz = criar_matriz_kmer(seq)
    if n_proteinas == 0:
        print("Shape da matriz original:", matriz.shape)  # (400, 400)
    vetor = matriz.astype(np.float32).reshape(-1)
    if n_proteinas == 0:
        print("Shape antes do PCA (vetor achado):", vetor.shape)  # (160000,)
    batch.append(vetor)
    n_proteinas += 1

    # treino incremental e registro de progresso
    if len(batch) == batch_size:
        X_batch = np.array(batch, dtype=np.float32)
        ipca.partial_fit(X_batch)

        # salvar progresso ANTES de limpar o batch
        np.savez_compressed("progresso_pca.npz", nomes=nomes, classes=classes, batch=X_batch)
        with open("ipca_parcial.pkl", "wb") as f:
            pickle.dump(ipca, f)

        batch = []

        progresso = (n_proteinas / total_proteinas) * 100
        print(f"Treinamento PCA: {progresso:.1f}% concluído ({n_proteinas}/{total_proteinas})")

# Processar o que sobrou
if batch:
    if len(batch) >= n_componentes:  # só faz partial_fit se batch grande o suficiente
        X_batch = np.array(batch, dtype=np.float32)
        ipca.partial_fit(X_batch)
    batch = []
  
print(len(nomes), len(classes))
print("Exemplo:", nomes[0], classes[0])

# 2️⃣ Transformar cada matriz em vetor PCA **uma por vez** para economizar RAM
X_pca_list = []
for record in SeqIO.parse(arquivo_fasta, "fasta"):
    matriz = criar_matriz_kmer(str(record.seq))
    vetor = matriz.astype(np.float32).reshape(-1)
    vetor_pca = ipca.transform(vetor.reshape(1, -1))
    X_pca_list.append(vetor_pca)

X_pca = np.vstack(X_pca_list)
print("Shape depois do PCA:", X_pca.shape)  # (n_proteinas, 300)

# salvar para não precisar processar novamente

# nomes -> array de strings
nomes_arr = np.array(nomes, dtype=object)
classes_arr = np.array(classes, dtype=object)
# X_pca já é um array float32 (shape: n_proteinas x 300)

# Caminho
arquivo_saida = "dataFrame_protein(PCA).npz"

# Salvar tudo compactado
np.savez_compressed(arquivo_saida,
                    nomes=nomes_arr,
                    classes=classes_arr,
                    vetores_pca=X_pca)

print("Dados salvos em:", arquivo_saida)
