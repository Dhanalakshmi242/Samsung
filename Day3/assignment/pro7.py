import re
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# -----------------------------
# Read the document
# -----------------------------
with open("document.txt", "r", encoding="utf-8") as file:
    text = file.read()

# -----------------------------
# Preprocessing
# -----------------------------

# Convert to lowercase
text = text.lower()

# Remove punctuation
text = re.sub(r"[^\w\s]", "", text)

# Split into sentences
sentences = text.split("\n")

# Tokenize
tokenized_sentences = []

for sentence in sentences:
    words = sentence.split()
    if len(words) > 0:
        tokenized_sentences.append(words)

print("\nTokenized Sentences:")
print(tokenized_sentences)

# -----------------------------
# Train Word2Vec Model
# -----------------------------
model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=2
)

# -----------------------------
# Vocabulary Information
# -----------------------------
print("\nVocabulary Size:", len(model.wv.index_to_key))
print("Embedding Dimension:", model.vector_size)

# -----------------------------
# Similar Words
# -----------------------------
words = ["ai", "futuristic", "robot", "city", "technology"]

for word in words:
    print(f"\nMost similar words to '{word}':")

    if word in model.wv:
        similar = model.wv.most_similar(word, topn=10)

        for w, score in similar:
            print(f"{w:15} {score:.4f}")
    else:
        print("Word not found in vocabulary.")

# -----------------------------
# Cosine Similarity
# -----------------------------
pairs = [
    ("ai", "technology"),
    ("robot", "ai"),
    ("city", "futuristic")
]

print("\nCosine Similarity")

for w1, w2 in pairs:

    if w1 in model.wv and w2 in model.wv:

        sim = model.wv.similarity(w1, w2)

        print(f"{w1} <-> {w2} : {sim:.4f}")

# -----------------------------
# PCA Visualization
# -----------------------------
selected_words = []

for word in words:
    if word in model.wv:
        selected_words.append(word)

vectors = [model.wv[word] for word in selected_words]

pca = PCA(n_components=2)

result = pca.fit_transform(vectors)

plt.figure(figsize=(8,6))

for i, word in enumerate(selected_words):

    plt.scatter(result[i,0], result[i,1])

    plt.text(result[i,0]+0.01,
             result[i,1]+0.01,
             word)

plt.title("Word Embeddings using PCA")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.show()

#py -3.12 -m pip install gensim scikit-learn matplotlib nltk