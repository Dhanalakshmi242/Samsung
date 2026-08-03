#Document Term Matrix and Term Document Matrix
#In natural language processing,  a document term matrix(DTM) is a mathematical matrix that describes the frequency of terms that appear
#  in a collection of documents. In a DTM, rows correspond to documents in the corpus,  and columns correspond to terms(words)
#  from the vocabulary.Each cell(i,j) contains the frequency (or weight, like TF_IDF) of term j in document i.

from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
from IPython.display import display
corpus_dtm_tdm = ["The quick brown for jumps over the lazy dog", "The dog barks loudly at the cat",
                  "A brown bear is a large mammal","A red fox is a cunning animal"]

#Initialize CountVectorizer(to get term frequencies)
vectorizer_dtm_tdm = CountVectorizer()


#Create the Document Term Matrix(DTM)
#fit_transform returns a sparse matrix, so we convert it to a dense array
dtm_sparse = vectorizer_dtm_tdm.fit_transform(corpus_dtm_tdm)
dtm_dense = dtm_sparse.toarray()

#Get feature names (terms/words)
terms = vectorizer_dtm_tdm.get_feature_names_out()

#Create a Pandas DataFrame for better visualization of DTM
dtm_df = pd.DataFrame(dtm_dense , columns=terms,index=[f'Document {i+1}' for i in range(len(corpus_dtm_tdm))])
print("\n--- Document Term Matrix (DTM) ---")
display(dtm_df)

#Create the Term Document Matrix (TDM) by transposing the DTM
tdm_df = dtm_df.transpose()
print("\n--- Term Document Matrix (TDM) ---")
display(tdm_df)
print("\nVocabulary (words and their indices):")
print(vectorizer_dtm_tdm.vocabulary_)

