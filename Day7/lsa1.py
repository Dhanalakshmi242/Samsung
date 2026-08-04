import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.datasets import fetch_20newsgroups

# Download NLTK resources
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
categories = [
    'alt.atheism',
    'soc.religion.christian',
    'comp.graphics',
    'sci.med'
]

newsgroups = fetch_20newsgroups(
    subset='train',
    categories=categories,
    remove=('headers', 'footers', 'quotes'),
    shuffle=True,
    random_state=42
)

documents = newsgroups.data

# Preprocessing
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    words = nltk.word_tokenize(text.lower())

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word.isalpha() and word not in stop_words
    ]

    return " ".join(words)

print("Preprocessing documents...")

preprocessed_documents = [preprocess(doc) for doc in documents]

# TF-IDF
vectorizer = TfidfVectorizer(
    max_df=0.95,
    min_df=2
)

tfidf_matrix = vectorizer.fit_transform(preprocessed_documents)

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)
from sklearn.decomposition import TruncatedSVD

num_components = 1000

lsa_model = TruncatedSVD(
    n_components=num_components,
    random_state=42
)

lsa_matrix = lsa_model.fit_transform(tfidf_matrix)

print("\nLSA Matrix Shape:", lsa_matrix.shape)

explained_variance = lsa_model.explained_variance_ratio_.sum()

print(f"\nExplained Variance: {explained_variance:.4f}")