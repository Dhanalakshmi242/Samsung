from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter
import pandas as pd

# Dataset
prompts = [
    "Create a futuristic smart city with flying cars during sunset.",
    "Design an AI powered robot helping doctors in a modern hospital.",
    "Generate a magical fantasy forest with glowing trees and unicorns.",
    "Create an educational classroom using virtual reality technology.",
    "Show astronauts exploring Mars with advanced space technology.",
    "Design a sustainable agriculture farm using AI powered drones.",
    "Generate an underwater city with beautiful blue lighting.",
    "Create a historical ancient kingdom with kings and warriors.",
    "Design a cyberpunk street at night with neon lights.",
    "Illustrate an intelligent humanoid robot teaching students."
]

# -------------------------------------------------
# 1 & 2. Create Bag of Words Representation
# -------------------------------------------------

vectorizer = CountVectorizer()

bow_matrix = vectorizer.fit_transform(prompts)

vocabulary = vectorizer.get_feature_names_out()

# -------------------------------------------------
# 3. Display Vocabulary
# -------------------------------------------------

print("=" * 70)
print("Vocabulary")
print("=" * 70)

print(vocabulary)

# -------------------------------------------------
# Bag of Words Matrix
# -------------------------------------------------

bow_df = pd.DataFrame(
    bow_matrix.toarray(),
    columns=vocabulary
)

print("\n")
print("=" * 70)
print("Bag of Words Matrix")
print("=" * 70)

print(bow_df)

# -------------------------------------------------
# Shape
# -------------------------------------------------

print("\nMatrix Shape :", bow_matrix.shape)

# -------------------------------------------------
# 4. Top 20 Frequent Words
# -------------------------------------------------

word_counts = bow_matrix.toarray().sum(axis=0)

frequency = dict(zip(vocabulary, word_counts))

top20 = Counter(frequency).most_common(20)

print("\n")
print("=" * 70)
print("Top 20 Frequent Words")
print("=" * 70)

for word, count in top20:
    print(f"{word:15} : {count}")

# -------------------------------------------------
# 5. Compare Two Prompts
# -------------------------------------------------

doc1 = 0
doc2 = 1

print("\n")
print("=" * 70)
print("Comparison of Prompt 1 and Prompt 2")
print("=" * 70)

print("\nPrompt 1")
print(prompts[doc1])

print("\nBoW Vector")
print(bow_df.iloc[doc1])

print("\nPrompt 2")
print(prompts[doc2])

print("\nBoW Vector")
print(bow_df.iloc[doc2])

# -------------------------------------------------
# Common Words
# -------------------------------------------------

words_doc1 = set(prompts[doc1].lower().split())
words_doc2 = set(prompts[doc2].lower().split())

common = words_doc1.intersection(words_doc2)

print("\nCommon Words")
print(common)

# -------------------------------------------------
# Explanation
# -------------------------------------------------

print("\n")
print("=" * 70)
print("Comparison")
print("=" * 70)

print("""
Bag of Words converts every document into numbers.

Each row represents a document.

Each column represents a unique word.

Each value represents the frequency of that word in the document.

Advantages
-----------
1. Simple
2. Easy to understand
3. Works well for many ML algorithms

Limitations
------------
1. Ignores word order
2. Ignores meaning
3. Produces sparse matrices
""")