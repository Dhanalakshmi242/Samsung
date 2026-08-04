#TF_IDF and Bag of Words on the inbuilt datasets


from sklearn.datasets import fetch_20newsgroups
#Load a subset of the 20 Newsgroup dataset for faster processing
categories = ['alt.atheism','soc.religion.christian','comp.graphics','sci.med']
newsgroups_train = fetch_20newsgroups(subset='train',categories=categories,shuffle=True,random_state=42)

data=newsgroups_train.data
target_names=newsgroups_train.target_names
print(f"Number of documnet:{len(data)}")
print(f"Categories:{target_names}")
print("\nExample documnet (first 200 characters):\n")
print(data[0][:200])