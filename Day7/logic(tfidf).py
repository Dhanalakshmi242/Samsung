# Logistic Regression using TF-IDF

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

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

# --------------------------------------------------
# Split Dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    data,
    target,
    test_size=0.2,
    random_state=42
)

print("Training Documents :", len(X_train))
print("Testing Documents  :", len(X_test))

# --------------------------------------------------
# TF-IDF Vectorization
# --------------------------------------------------

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=1000
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print("\nVocabulary Size :", len(tfidf_vectorizer.get_feature_names_out()))
print("Training Matrix Shape :", X_train_tfidf.shape)
print("Testing Matrix Shape  :", X_test_tfidf.shape)

# --------------------------------------------------
# Logistic Regression Model
# --------------------------------------------------

logistic_model = LogisticRegression(
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train_tfidf, y_train)

print("\nModel Trained Successfully!")

# --------------------------------------------------
# Prediction
# --------------------------------------------------

y_pred = logistic_model.predict(X_test_tfidf)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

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

# --------------------------------------------------
# Predict a New Document
# --------------------------------------------------

new_document = [
    "The doctor prescribed medicine for the patient's treatment."
]

new_vector = tfidf_vectorizer.transform(new_document)

prediction = logistic_model.predict(new_vector)[0]

probability = logistic_model.predict_proba(new_vector)[0]

print("\n------------------------------")
print("New Document:")
print(new_document[0])

print("\nPredicted Category:")
print(target_names[prediction])

print("\nPrediction Probabilities:")

for i, category in enumerate(target_names):
    print(f"{category}: {probability[i]:.4f}")