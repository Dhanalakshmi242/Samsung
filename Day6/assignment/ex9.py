import re
import math
from collections import Counter, defaultdict

# ---------------------------------------------------
# Dataset
# ---------------------------------------------------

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

# ---------------------------------------------------
# Stop Words
# ---------------------------------------------------

stop_words = {
    "a","an","the","is","are","and","or","of",
    "to","in","on","with","at","for","by",
    "using","during"
}

# ---------------------------------------------------
# Tokenization
# ---------------------------------------------------

def tokenize(text):
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    return [word for word in words if word not in stop_words]

tokenized_docs = [tokenize(doc) for doc in prompts]

print("="*70)
print("Tokenized Documents")
print("="*70)

for i, doc in enumerate(tokenized_docs):
    print(f"Document {i+1}: {doc}")

# ---------------------------------------------------
# TF Calculation
# ---------------------------------------------------

def compute_tf(words):

    tf = Counter(words)

    total = len(words)

    for word in tf:
        tf[word] = tf[word] / total

    return tf

tf_scores = [compute_tf(doc) for doc in tokenized_docs]

# ---------------------------------------------------
# IDF Calculation
# ---------------------------------------------------

def compute_idf(docs):

    idf = {}

    N = len(docs)

    df = defaultdict(int)

    for doc in docs:
        for word in set(doc):
            df[word] += 1

    for word, count in df.items():
        idf[word] = math.log((N+1)/(count+1)) + 1

    return idf

idf_scores = compute_idf(tokenized_docs)

# ---------------------------------------------------
# TF-IDF
# ---------------------------------------------------

tfidf_documents = []

for tf in tf_scores:

    tfidf = {}

    for word in tf:
        tfidf[word] = tf[word] * idf_scores[word]

    tfidf_documents.append(tfidf)

# ---------------------------------------------------
# TF Table
# ---------------------------------------------------

print("\n")
print("="*70)
print("TF Table")
print("="*70)

for i, tf in enumerate(tf_scores):

    print(f"\nDocument {i+1}")

    for word, score in sorted(tf.items()):
        print(f"{word:15} {score:.3f}")

# ---------------------------------------------------
# IDF Table
# ---------------------------------------------------

print("\n")
print("="*70)
print("IDF Table")
print("="*70)

for word, score in sorted(idf_scores.items()):
    print(f"{word:15} {score:.3f}")

# ---------------------------------------------------
# TF-IDF Table
# ---------------------------------------------------

print("\n")
print("="*70)
print("TF-IDF Table")
print("="*70)

for i, tfidf in enumerate(tfidf_documents):

    print(f"\nDocument {i+1}")

    for word, score in sorted(tfidf.items(),
                              key=lambda x:x[1],
                              reverse=True):

        print(f"{word:15} {score:.3f}")

# ---------------------------------------------------
# Top 10 Keywords
# ---------------------------------------------------

print("\n")
print("="*70)
print("Top 10 Keywords")
print("="*70)

for i, tfidf in enumerate(tfidf_documents):

    print(f"\nDocument {i+1}")

    top10 = sorted(tfidf.items(),
                   key=lambda x:x[1],
                   reverse=True)[:10]

    for word, score in top10:
        print(f"{word:15} {score:.3f}")

# ---------------------------------------------------
# Comparison with sklearn
# ---------------------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words='english')

matrix = vectorizer.fit_transform(prompts)

print("\n")
print("="*70)
print("Scikit-Learn TF-IDF")
print("="*70)

print("Shape :", matrix.shape)

print("Vocabulary Size :", len(vectorizer.get_feature_names_out()))