#Navie Bayes Classifier using TF_IDF
#Similar to the bag of words approch, TF_IDF can also be used as the feature representation for a navie bayes classifer .
#  TF_IDF weights words based on their importance not just within a document , but across the entire corpus, 
# giving more weight to rare but important words and less to common words.
#1. Split Data,TF_IDf Vectorization,Model Training , Prediction and evaluation

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

#Using the same sample dataset from the Bag of Words Naive Bayes example
#documents_nb and labels_nb are already deined in the notebook.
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
#1. Split data into training and testing sets
X_train_tfidf, X_test_tfidf,y_train_tfidf, y_test_tfidf = train_test_split(documents_nb,labels_nb,test_size=0.3,random_state=42)

print("--- Data Split (TF_IDF) ---")
print(f"Training documents: {len(X_train_tfidf)}")
print(f"Testing documents: {len(X_test_tfidf)}")

#2. Create TF_IDF representation using TF_IDF Vectorrizer
#This step builds the vocabulary and converts text into TF_IDF vectors.
vectorizer_tfidf = TfidfVectorizer()
X_train_tfidf_vec = vectorizer_tfidf.fit_transform(X_train_tfidf)
X_test_tfidf_vec = vectorizer_tfidf.transform(X_test_tfidf)
print("\n--- TF_IDF Vectorization ---")
print(f"Vocabulary size : {len(vectorizer_tfidf.get_feature_names_out())}")
print(f"X_train_tfidf_vec shape: {X_train_tfidf_vec.shape}")
print(f"X_test_tfidf_vec shape: {X_test_tfidf_vec.shape}")

#3.Train a Multinomial Navie Bayes classifier
#Multinomial Naive Bayes is generally suitable for count data, but often performs
classifier_tfidf = MultinomialNB()
classifier_tfidf.fit(X_train_tfidf_vec,y_train_tfidf)
print("\n--- Model Training completed (TF_IDF)---")

#4. Make predictions on the etst set
y_pred_tfidf = classifier_tfidf.predict(X_test_tfidf_vec)

#5.Evaluate the model
accuracy_tfidf = accuracy_score(y_test_tfidf,y_pred_tfidf)
report_tfidf = classification_report(y_test_tfidf,y_pred_tfidf,zero_division=0)
print("\n--- Model Evaluation(TF_IDF)---")
print(f"Accuracy: {accuracy_tfidf:.2f}")
print("Classification Report:")
print(report_tfidf)

#Demonstrate with a new , unseen sentence
new_review_tfidf = ["This was average film,nothing special."]
new_review_tfidf_vec = vectorizer_tfidf.transform(new_review_tfidf)
predicted_class_tfidf = classifier_tfidf.predict(new_review_tfidf_vec)[0]
predicted_proba_tfidf = classifier_tfidf.predict_proba(new_review_tfidf_vec)[0]
sentiment_map = {0: "Negative", 1:"Positive"}
print("\n--- Prediction on New Review(TF_IDF) ---")
print(f"Review: '{new_review_tfidf[0]}'\n")
print(f"Predicted Class : {predicted_class_tfidf} ({sentiment_map[predicted_class_tfidf]})")
print(f"Prediction Probabilites (Negative , Psoitive): {predicted_proba_tfidf}")