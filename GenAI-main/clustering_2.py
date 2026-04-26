import gensim.downloader as api
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

print("Loading pre-trained word vectors...")
model = api.load('glove-wiki-gigaword-100')

sports_words = [
    'soccer', 'football', 'basketball', 'player', 'team',
    'coach', 'referee', 'goal', 'championship', 'league'
]

word_vectors = [model[word] for word in sports_words]

print("Performing dimensionality reduction...")
pca = PCA(n_components=2)
pca_result = pca.fit_transform(word_vectors)

# Visualize the word embeddings in 2D
plt.figure(figsize=(10, 6))
plt.scatter(pca_result[:, 0], pca_result[:, 1])

# Annotate words on the 2D plot
for i, word in enumerate(sports_words):
    plt.text(
        pca_result[i, 0] + 0.01,
        pca_result[i, 1] + 0.01,
        word,
        fontsize=12
    )

plt.title("2D Visualization of Sports-related Word Embeddings")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.grid(True)
plt.show()

