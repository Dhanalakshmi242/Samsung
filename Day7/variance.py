# ==========================================
# Interpretation of Explained Variance in LSA
# Count Vectorization for LDA
# ==========================================

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer

# ------------------------------------------
# Download NLTK Resources (Run only once)
# ------------------------------------------
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# ------------------------------------------
# Load Dataset
# ------------------------------------------
categories = [
    'alt.atheism',
    'soc.religion.christian',
    'comp.graphics',
    'sci.med'
]

newsgroups_train = fetch_20newsgroups(
    subset='train',
    categories=categories,
    shuffle=True,
    random_state=42,
    remove=('headers', 'footers', 'quotes')
)

documents = newsgroups_train.data

print("Number of Documents:", len(documents))

# ------------------------------------------
# Text Preprocessing
# ------------------------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    tokens = nltk.word_tokenize(text.lower())

    filtered_tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word.isalpha() and word not in stop_words
    ]

    return " ".join(filtered_tokens)

print("\nPreprocessing Documents...")

preprocessed_documents = [
    preprocess_text(doc)
    for doc in documents
]

print("Preprocessing Completed!")

# ------------------------------------------
# Count Vectorization
# ------------------------------------------
count_vectorizer = CountVectorizer(
    max_df=0.95,
    min_df=2,
    stop_words='english'
)

count_matrix = count_vectorizer.fit_transform(preprocessed_documents)

print("\nCount Matrix Shape:", count_matrix.shape)

# ------------------------------------------
# Vocabulary Information
# ------------------------------------------
feature_names = count_vectorizer.get_feature_names_out()

print("\nVocabulary Size:", len(feature_names))

print("\nFirst 20 Words in Vocabulary:")
print(feature_names[:20])

# ------------------------------------------
# Display First Document Vector
# ------------------------------------------
print("\nFirst Document Vector Shape:")
print(count_matrix[0].shape)

print("\nFirst 20 Values of First Document:")
print(count_matrix[0].toarray()[0][:20])