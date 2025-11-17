## TRATAMENTO COM BASE ORTOGONAL E 20 AMINOÁCIDOS
from Bio import SeqIO
import re
import numpy as np
from sklearn.decomposition import IncrementalPCA
import pickle
import os

# === CONFIGURAÇÕES ===
arquivo_fasta = "astral_sequences.fa"  # ajuste o caminho se necessário
arquivo_saida = "dataFrame_protein(BO).npz"
batch_size = 500 # número de proteínas processadas por vez
n_componentes = 300  # número de dimensões finais
aminoacidos = "ACDEFGHIKLMNPQRSTVWY"

# === MAPEAMENTO ===
mapa_aa = {aa: i for i, aa in enumerate(aminoacidos)}
tam = len(aminoacidos) ** 2  # 400 posições
print(f"Dimensão da matriz: {tam}x{tam} ({tam**2:,} posições)")

# === FUNÇÃO PARA MATRIZ ===
def criar_matriz_kmer(sequencia, k=5):
    alpha = len(aminoacidos)
    matriz = np.zeros((tam, tam), dtype=np.bool_)
    for i in range(len(sequencia) - k + 1):
        janela = sequencia[i:i+k]
        try:
            idx1 = mapa_aa[janela[0]] * alpha + mapa_aa[janela[1]]
            idx2 = mapa_aa[janela[3]] * alpha + mapa_aa[janela[4]]
            matriz[idx1, idx2] = 1
        except KeyError:
            continue
    return matriz

# === VARIÁVEIS AUXILIARES ===
nomes = []
classes = []
pca = IncrementalPCA(n_components=n_componentes)

# === CONTAR TOTAL DE PROTEÍNAS ===
total_proteinas = sum(1 for _ in SeqIO.parse(arquivo_fasta, "fasta"))
print(f"Total de proteínas encontradas: {total_proteinas}")

# === 1ª PASSAGEM: FIT PARCIAL DO PCA ===
buffer_X = []
for i, record in enumerate(SeqIO.parse(arquivo_fasta, "fasta"), 1):
    header = record.description
    nomes.append(record.id)
    match = re.search(r'([a-z]\.\d+\.\d+\.\d+)', header)
    classes.append(match.group(1) if match else None)
    
    seq = str(record.seq).upper()
    matriz = criar_matriz_kmer(seq)
    vetor = matriz.ravel().astype(np.float32)
    buffer_X.append(vetor)

    if i % batch_size == 0:
        if len(buffer_X) >= n_componentes:  # evita erro se batch menor que n_componentes
            X_batch = np.array(buffer_X, dtype=np.float32)
            pca.partial_fit(X_batch)
        buffer_X.clear()
        n_proteinas = i
        porcentagem = (n_proteinas / total_proteinas) * 100
        print(f"Treinadas {n_proteinas}/{total_proteinas} proteínas ({porcentagem:.2f}%)")

# Último batch (caso sobre)
if buffer_X:
    if len(buffer_X) >= n_componentes:
        X_batch = np.array(buffer_X, dtype=np.float32)
        pca.partial_fit(X_batch)
    buffer_X.clear()

print("✅ Treinamento IncrementalPCA concluído!")

# === 2ª PASSAGEM: TRANSFORMAÇÃO FINAL ===
X_reduzido = []
buffer_X = []
for i, record in enumerate(SeqIO.parse(arquivo_fasta, "fasta"), 1):
    seq = str(record.seq).upper()
    matriz = criar_matriz_kmer(seq)
    vetor = matriz.ravel().astype(np.float32)
    buffer_X.append(vetor)

    if i % batch_size == 0:
        X_batch = np.array(buffer_X, dtype=np.float32)
        X_reduzido.append(pca.transform(X_batch))
        buffer_X.clear()
        print(f"Transformadas {i} proteínas...")

if buffer_X:
    X_batch = np.array(buffer_X, dtype=np.float32)
    X_reduzido.append(pca.transform(X_batch))

X_ortogonal = np.vstack(X_reduzido)
print("Shape final após PCA incremental:", X_ortogonal.shape)

# === SALVAMENTO ===
nomes_arr = np.array(nomes, dtype=object)
classes_arr = np.array(classes, dtype=object)

np.savez_compressed(
    arquivo_saida,
    nomes=nomes_arr,
    classes=classes_arr,
    vetores_pca=X_ortogonal
)

print("💾 Dados salvos em:", arquivo_saida)
