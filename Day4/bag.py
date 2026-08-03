#Bag Of Words
#bag of words is a simplified representation of text that treats a document as an unordered collection of words,
#  disregarding grammar and even word order. the goal is to represent text as a numerical vector tht captures the frequency of words
#  in a document

from sklearn.feature_extraction.text import CountVectorizer
corpus_bow = ["the quick brown fox jumps over the lazy dog", "The dog barks loudly at the cat", 
              "The cat slepps peacefully on the mat","A brown bear is a large mammal","A red fox is a cunning animal"]

#Initialize CountVectorizer #It tokenizes the text snd builds a vocabulary of all known words
vectorizer_bow = CountVectorizer()

#Fit the vectorizer to the corpus and transform the corpus into a BoW matrix
#Each row represents a document,  and each column represnts a word in the vocabulary
#The cell value is the frequency of that word in the document

bow_matrix = vectorizer_bow.fit_transform(corpus_bow)

#Get the vocabulary (feture names)
feature_names_bow = vectorizer_bow.get_feature_names_out()
print("Vocabulary (words and their indices):")
print(vectorizer_bow.vocabulary_)
print("\nBag of Words Matrix (sparse representation): \n",bow_matrix)
print("\nBag of Words Matrix (dense represntation): n", bow_matrix.toarray())
print(f"\nFeature Names: {feature_names_bow}")