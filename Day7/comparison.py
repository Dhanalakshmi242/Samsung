from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.datasets import fetch_20newsgroups

#Load a subset of the 20 Newsgroup dataset for faster processing
categories = ['alt.atheism','soc.religion.christian','comp.graphics','sci.med']
newsgroups_train = fetch_20newsgroups(subset='train',categories=categories,shuffle=True,random_state=42)

data=newsgroups_train.data
target_names=newsgroups_train.target_names
#Split the datasets into training and testing sets
X_train,X_test,y_train,y_test = train_test_split(data,newsgroups_train.target,test_size=0.2,random_state=42)