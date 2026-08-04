#Bag Of Words
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
#Load a subset of the 20 Newsgroup dataset for faster processing
categories = ['alt.atheism','soc.religion.christian','comp.graphics','sci.med']
newsgroups_train = fetch_20newsgroups(subset='train',categories=categories,shuffle=True,random_state=42)

data=newsgroups_train.data
target_names=newsgroups_train.target_names

count_vectorizer = CountVectorizer(stop_words='english',max_features=1000)

#Fit and transform the data
X_counts = count_vectorizer.fit_transform(data)
print(f"Shape of Bag of Words matrix:{X_counts.shape} ")
print("\nFirst 5 features (words):\n")
print(count_vectorizer.get_feature_names_out()[:5])
print("\nSample document vector (first document,first 10 counts):\n")
print(X_counts[0,:10].toarray())

#rows == Document
#columns = Words(features)
