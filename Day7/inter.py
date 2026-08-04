# ===============================
# Latent Semantic Analysis (LSA)
# ===============================

import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# -------------------------------
# Download NLTK resources
# -------------------------------
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# -------------------------------
# Load Dataset
# -------------------------------
categories = [
    'alt.atheism',
    'soc.religion.christian',
    'comp.graphics',
    'sci.med'
]

newsgroups = fetch_20newsgroups(
    subset='train',
    categories=categories,
    shuffle=True,
    random_state=42,
    remove=('headers', 'footers', 'quotes')
)

documents = newsgroups.data

print("===================================")
print("Latent Semantic Analysis (LSA)")
print("===================================")
print("Number of Documents:", len(documents))
print()

# -------------------------------
# Preprocessing
# -------------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    words = nltk.word_tokenize(text.lower())

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word.isalpha() and word not in stop_words
    ]

    return " ".join(words)

print("Preprocessing documents...")

preprocessed_documents = [
    preprocess_text(doc)
    for doc in documents
]

print("Preprocessing Completed.\n")

# -------------------------------
# TF-IDF Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(
    max_df=0.95,
    min_df=2,
    stop_words='english'
)

tfidf_matrix = vectorizer.fit_transform(preprocessed_documents)

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

# -------------------------------
# Apply LSA using Truncated SVD
# -------------------------------
num_components = 10

lsa_model = TruncatedSVD(
    n_components=num_components,
    random_state=42
)

lsa_matrix = lsa_model.fit_transform(tfidf_matrix)

print("\nLSA Matrix Shape:", lsa_matrix.shape)

# -------------------------------
# Explained Variance
# -------------------------------
explained_variance = lsa_model.explained_variance_ratio_.sum()

print(f"\nTotal Explained Variance: {explained_variance:.4f}")

# -------------------------------
# Display Topics
# -------------------------------

def display_topics(model, feature_names, num_top_words):

    for topic_idx, topic in enumerate(model.components_):

        print(f"\nTopic {topic_idx + 1}")

        top_words = [
            feature_names[i]
            for i in topic.argsort()[:-num_top_words-1:-1]
        ]

        print(", ".join(top_words))

feature_names = vectorizer.get_feature_names_out()

print("\n===================================")
print("Top Words in Each Topic")
print("===================================")

display_topics(
    lsa_model,
    feature_names,
    10
)

# -------------------------------
# Show Reduced Vectors
# -------------------------------

print("\n===================================")
print("First 5 Document Vectors")
print("===================================")

for i in range(5):
    print(f"\nDocument {i+1}")
    print(np.round(lsa_matrix[i], 4))