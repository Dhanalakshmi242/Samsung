# Naive Bayes Classifier using Bag of Words

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Dataset (Movie Reviews)
documents_nb = [
    "This movie is fantastic and I love it",
    "What a terrible film, I hated it",
    "A really great performance",
    "So boring, I fell asleep",
    "Absolutely brilliant acting",
    "Not worth the money",
    "Highly recommended",
    "Could have been better",
    "The acting was superb and the story gripping",
    "Worst film ever, a complete waste of time"
]

labels_nb = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

# 1. Split data
X_train, X_test, y_train, y_test = train_test_split(
    documents_nb,
    labels_nb,
    test_size=0.3,
    random_state=42
)

print("--- Data Split ---")
print("Training documents:", len(X_train))
print("Testing documents:", len(X_test))

# 2. Bag of Words
vectorizer_nb = CountVectorizer()

X_train_bow = vectorizer_nb.fit_transform(X_train)
X_test_bow = vectorizer_nb.transform(X_test)

print("\n--- Bag of Words Vectorization ---")
print("Vocabulary Size:", len(vectorizer_nb.get_feature_names_out()))
print("Training Shape:", X_train_bow.shape)
print("Testing Shape:", X_test_bow.shape)

# 3. Train Naive Bayes
classifier_nb = MultinomialNB()
classifier_nb.fit(X_train_bow, y_train)

print("\n--- Model Training Completed ---")

# 4. Prediction
y_pred_nb = classifier_nb.predict(X_test_bow)

# 5. Evaluation
accuracy = accuracy_score(y_test, y_pred_nb)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_nb))

# 6. Predict a New Review
new_review = ["This was an average film, nothing special."]

new_review_bow = vectorizer_nb.transform(new_review)

predicted_class = classifier_nb.predict(new_review_bow)[0]
predicted_proba = classifier_nb.predict_proba(new_review_bow)[0]

sentiment_map = {
    0: "Negative",
    1: "Positive"
}

print("\n--- Prediction on New Review ---")
print("Review:", new_review[0])
print("Predicted Class:", predicted_class, "-", sentiment_map[predicted_class])
print("Prediction Probabilities:")
print("Negative =", predicted_proba[0])
print("Positive =", predicted_proba[1])