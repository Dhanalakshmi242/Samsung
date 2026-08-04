# Visualize Document - Topic Distribution

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# Load Dataset
# -----------------------

categories = [
    "alt.atheism",
    "soc.religion.christian",
    "comp.graphics",
    "sci.med"
]

newsgroups_train = fetch_20newsgroups(
    subset="train",
    categories=categories,
    shuffle=True,
    random_state=42,
    remove=("headers", "footers", "quotes")
)

documents = newsgroups_train.data

# -----------------------
# TF-IDF
# -----------------------

vectorizer = TfidfVectorizer(
    max_df=0.95,
    min_df=2,
    stop_words="english"
)

tfidf_matrix = vectorizer.fit_transform(documents)

# -----------------------
# LSA
# -----------------------

num_components = 10

lsa_model = TruncatedSVD(
    n_components=num_components,
    random_state=42
)

lsa_matrix = lsa_model.fit_transform(tfidf_matrix)

# -----------------------
# Create DataFrame
# -----------------------

lsa_df = pd.DataFrame(
    lsa_matrix,
    columns=[f"Topic {i+1}" for i in range(num_components)]
)

lsa_df["target"] = newsgroups_train.target

lsa_df["target_name"] = np.array(
    newsgroups_train.target_names
)[newsgroups_train.target]

# -----------------------
# Plot
# -----------------------

plt.figure(figsize=(12,8))

sns.scatterplot(
    data=lsa_df,
    x="Topic 1",
    y="Topic 2",
    hue="target_name",
    alpha=0.7
)

plt.title("Document Distribution Across LSA Topic 1 and Topic 2")

plt.xlabel("LSA Topic 1")
plt.ylabel("LSA Topic 2")

plt.legend(bbox_to_anchor=(1.05,1),loc='upper left')
plt.grid(True,linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()