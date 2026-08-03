# Language Model Processing using Sentence Transformers

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Load the pre-trained Sentence Transformer model
print("Loading Sentence Transformer model...")
model_st = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded successfully.")

# 2. Define a list of sentences
sentences_st = [
    "The cat sat on the mat.",
    "The cat is sleeping peacefully on the rug.",
    "Dog is playing with a ball.",
    "A canine is fetching a frisbee.",
    "How deep is the ocean?",
    "What is the depth of the sea?"
]

# 3. Encode the sentences into dense vectors
print("\nGenerating sentence embeddings...")
sentence_embeddings = model_st.encode(sentences_st)

print("Embeddings generated successfully.")

print(f"\nShape of sentence embeddings: {sentence_embeddings.shape}")
print(f"First embedding (first 10 values):")
print(sentence_embeddings[0][:10])

# -------------------------------------------------------
# 4. Semantic Similarity Examples
# -------------------------------------------------------

print("\n========== Semantic Similarity ==========")

# Example 1
similarity1 = cosine_similarity(
    sentence_embeddings[0].reshape(1, -1),
    sentence_embeddings[1].reshape(1, -1)
)[0][0]

print(f"\nSentence 1: {sentences_st[0]}")
print(f"Sentence 2: {sentences_st[1]}")
print(f"Similarity: {similarity1:.4f}")

# Example 2
similarity2 = cosine_similarity(
    sentence_embeddings[0].reshape(1, -1),
    sentence_embeddings[2].reshape(1, -1)
)[0][0]

print(f"\nSentence 1: {sentences_st[0]}")
print(f"Sentence 2: {sentences_st[2]}")
print(f"Similarity: {similarity2:.4f}")

# Example 3
similarity3 = cosine_similarity(
    sentence_embeddings[4].reshape(1, -1),
    sentence_embeddings[5].reshape(1, -1)
)[0][0]

print(f"\nSentence 1: {sentences_st[4]}")
print(f"Sentence 2: {sentences_st[5]}")
print(f"Similarity: {similarity3:.4f}")

# -------------------------------------------------------
# 5. Find the Most Similar Sentence to a Query
# -------------------------------------------------------

query = "Animals that play with toys."

print("\nQuery:")
print(query)

# Generate embedding for query
query_embedding = model_st.encode([query])

# Compare with ALL sentence embeddings
similarities = cosine_similarity(query_embedding, sentence_embeddings)[0]

# Find most similar sentence
most_similar_idx = np.argmax(similarities)

print("\nSimilarity Scores:")
for i, score in enumerate(similarities):
    print(f"{i+1}. {sentences_st[i]} --> {score:.4f}")

print("\nMost Similar Sentence:")
print(sentences_st[most_similar_idx])

print(f"Similarity Score: {similarities[most_similar_idx]:.4f}")