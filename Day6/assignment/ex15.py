from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Step 1: Dataset
# -----------------------------

prompts = [
    "Create a futuristic smart city with flying cars.",
    "Design an AI powered robot helping doctors in a hospital.",
    "Generate a magical fantasy forest with unicorns.",
    "Create an educational classroom using virtual reality.",
    "Show astronauts exploring Mars.",
    "Design a smart agriculture farm using drones.",
    "Generate an underwater city with blue lighting.",
    "Ancient kings fighting historical battles.",
    "Develop advanced computer technology.",
    "Protect forests using green technology."
]

# -----------------------------
# Step 2: Load Pretrained Model
# -----------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate Sentence Embeddings
embeddings = model.encode(prompts)

# -----------------------------
# Step 3: Display Information
# -----------------------------

print("Embedding Dimension :", embeddings.shape[1])
print("Embedding Matrix Shape :", embeddings.shape)

# -----------------------------
# Step 4: Cosine Similarity
# -----------------------------

similarity_matrix = cosine_similarity(embeddings)

print("\nCosine Similarity Matrix\n")
print(similarity_matrix)

# -----------------------------
# Step 5: Most & Least Similar
# -----------------------------

pairs = []

for i in range(len(prompts)):
    for j in range(i+1, len(prompts)):
        pairs.append((similarity_matrix[i][j], i, j))

pairs.sort(reverse=True)

print("\nTop 3 Most Similar Prompts\n")

for score, i, j in pairs[:3]:
    print(prompts[i])
    print(prompts[j])
    print("Similarity:", round(score,3))
    print()

print("\nTop 3 Least Similar Prompts\n")

for score, i, j in pairs[-3:]:
    print(prompts[i])
    print(prompts[j])
    print("Similarity:", round(score,3))
    print()

# -----------------------------
# Step 6: PCA Visualization
# -----------------------------

pca = PCA(n_components=2)

points = pca.fit_transform(embeddings)

plt.figure(figsize=(8,6))

plt.scatter(points[:,0], points[:,1])

for i, txt in enumerate(range(len(prompts))):
    plt.annotate(i, (points[i,0], points[i,1]))

plt.title("Sentence Embeddings using PCA")

plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

plt.show()

# -----------------------------
# Step 7: New Prompt Prediction
# -----------------------------

new_prompt = "Generate an AI robot for healthcare."

new_embedding = model.encode([new_prompt])

scores = cosine_similarity(new_embedding, embeddings)[0]

top3 = np.argsort(scores)[::-1][:3]

print("\nNew Prompt :", new_prompt)

print("\nTop 3 Similar Prompts\n")

for index in top3:
    print(prompts[index])
    print("Similarity :", round(scores[index],3))
    print()
    