#latent dirichlet allocation (lda)
#lda is a generative probablistic model for collections of discrete data such as text corpora. lsa assumes that documents
#are a mixture of a small number of topics and that each word's 

from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import LatentDirichletAllocation

#apply count vectorization

from sklearn.feature_extraction.text import CountVectorizer

categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']

newsgroups_data = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))

documents = newsgroups_data.data

count_vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')

count_matrix = count_vectorizer.fit_transform(documents)

print(f"shape of count matrix: {count_matrix.shape}")