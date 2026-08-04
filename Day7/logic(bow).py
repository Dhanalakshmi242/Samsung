# Logistic Regression using Bag of Words

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ----------------------------------------------------
# Load Dataset
# ----------------------------------------------------

categories = [
    "alt.atheism",
    "soc.religion.christian",
    "comp.graphics",
    "sci.med"
]

newsgroups = fetch_20newsgroups(
    subset="train",
    categories=categories,
    shuffle=True,
    random_state=42
)

data = newsgroups.data
target = newsgroups.target
target_names = newsgroups.target_names

# ----------------------------------------------------
# Split Dataset
# ----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    data,
    target,
    test_size=0.2,
    random_state=42
)

print("Training Documents :", len(X_train))
print("Testing Documents  :", len(X_test))

# ----------------------------------------------------
# Bag of Words
# ----------------------------------------------------

vectorizer = CountVectorizer(
    stop_words="english",
    max_features=1000
)

X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

print("\nVocabulary Size :", len(vectorizer.get_feature_names_out()))
print("Training Matrix Shape :", X_train_counts.shape)
print("Testing Matrix Shape  :", X_test_counts.shape)

# ----------------------------------------------------
# Logistic Regression
# ----------------------------------------------------

logistic_model = LogisticRegression(
    solver="lbfgs",          # Supports multiclass
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train_counts, y_train)

print("\nModel Trained Successfully!")

# ----------------------------------------------------
# Prediction
# ----------------------------------------------------

y_pred = logistic_model.predict(X_test_counts)

# ----------------------------------------------------
# Evaluation
# ----------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", round(accuracy, 4))

print("\nClassification Report:\n")
print(classification_report(
    y_test,
    y_pred,
    target_names=target_names,
    zero_division=0
))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ----------------------------------------------------
# Predict New Text
# ----------------------------------------------------

new_text = [
    "Computer graphics are used for 3D image rendering."
]

new_vector = vectorizer.transform(new_text)

prediction = logistic_model.predict(new_vector)[0]

print("\n----------------------------------------")
print("New Text:")
print(new_text[0])

print("\nPredicted Category:")
print(target_names[prediction])

print("----------------------------------------")