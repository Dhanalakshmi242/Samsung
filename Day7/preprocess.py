#2. preprocessing for the text data
#1. Load the dataset
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
nltk.download('punkt_tab')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
newsgroups_data = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes')) #whuffle- simple random sampling

documents = newsgroups_data.data
def preprocess_text(text):
    #tokenize, lowercase, remove stop words, and lemmatize
    tokens = nltk.word_tokenize(text.lower())
    filtered_tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalpha]
    return " ".join(filtered_tokens)
print("applying preprocessing ...")
preprocessed_documents = [preprocess_text(doc) for doc in documents]
print("preprocessing complete.")
#apply tfidf vectorization
vectorizer = TfidfVectorizer(max_df = 0.95, min_df=2, stop_words='english')
tfidf_matrix = vectorizer.fit_transform(preprocessed_documents)
print(f"\nShape of TF-IDF matrix: {tfidf_matrix.shape}")