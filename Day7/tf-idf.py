#TF_IDF Vectorizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.datasets import fetch_20newsgroups

#Load a subset of the 20 Newsgroup dataset for faster processing
categories = ['alt.atheism','soc.religion.christian','comp.graphics','sci.med']
newsgroups_train = fetch_20newsgroups(subset='train',categories=categories,shuffle=True,random_state=42)

data=newsgroups_train.data
target_names=newsgroups_train.target_names

tfidf_vectorizer = TfidfVectorizer(stop_words='english',max_features=1000)

#Fit and transform the data
X_tfidf = tfidf_vectorizer.fit_transform(data)
print(f"Shape of TF_IDF matrix: {X_tfidf.shape}")
print("\nFirst 5 features (words):\n")
print(tfidf_vectorizer.get_feature_names_out()[:5])
print("\nSample document vector (first document,first 10 counts):\n")
print(X_tfidf[0,:10].toarray())