#Fit = Model Building
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score

#Load a subset of the 20 Newsgroup dataset for faster processing
categories = ['alt.atheism','soc.religion.christian','comp.graphics','sci.med']
newsgroups_train = fetch_20newsgroups(subset='train',categories=categories,shuffle=True,random_state=42)

data=newsgroups_train.data
target_names=newsgroups_train.target_names
#Split the datasets into training and testing sets
X_train,X_test,y_train,y_test = train_test_split(data,newsgroups_train.target,test_size=0.2,random_state=42)

data=newsgroups_train.data
target_names=newsgroups_train.target_names
tfidf_vectorizer_clf = TfidfVectorizer(stop_words="english",max_features=1000)

X_train_tfidf = tfidf_vectorizer_clf.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer_clf.transform(X_test)

#Train Multinomail Naive Bayes Classifier
clf_tfidf = MultinomialNB()
clf_tfidf.fit(X_train_tfidf,y_train)

#predict and evaluate
y_pred_tfidf = clf_tfidf.predict(X_test_tfidf)
accuracy_counts = accuracy_score(y_test,y_pred_tfidf)
print(f"TF_IDF (CountVectorizer) Classification Accuracy : {accuracy_counts:.4f}")

from sklearn.metrics import classification_report,confusion_matrix
#Evaluate the model
print("\nAccuracy:",accuracy_score(y_test,y_pred_tfidf))
print("\nClassification Report:\n",classification_report(y_test,y_pred_tfidf,target_names=target_names))
print("\nConfusion Matrix:\n", confusion_matrix(y_test,y_pred_tfidf))