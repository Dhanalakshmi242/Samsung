# Latent Semantic Analysis (LSA)

from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_20newsgroups

# Load a subset of the 20 Newsgroups dataset
categories = [
    'alt.atheism',
    'soc.religion.christian',
    'comp.graphics',
    'sci.med'
]

newsgroups_train = fetch_20newsgroups(
    subset='train',
    categories=categories,
    shuffle=True,
    random_state=42,
    remove=('headers', 'footers', 'quotes')
)

# Store data and labels
documents = newsgroups_train.data
targets = newsgroups_train.target
target_names = newsgroups_train.target_names

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    documents,
    targets,
    test_size=0.2,
    random_state=42
)

# Display information
print("Number of documents loaded:", len(documents))

print("\nTarget Categories:")
print(target_names)

print("\nTraining Documents:", len(X_train))
print("Testing Documents :", len(X_test))

print("\nFirst Document (first 500 characters):\n")
print(documents[0][:500])