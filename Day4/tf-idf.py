#TF_IDF(TERM FREQUENCY INVERSE DOCUMENT FREQUENCY)

import math
from collections import Counter, defaultdict
import re
def tokenize_text(text):
    "Tokenizes text by splitting on non alphanumeric character"
    return re.findall(r'\b\w+\b', text.lower())

def compute_tf(document):
    tf_dict = Counter(document)
    document_length = len(document)
    for word, count in tf_dict.items():
        tf_dict[word] = count / document_length
    return tf_dict
def compute_idf(corpus):
    idf_dict = {}
    N =len(corpus) #Total number of documents
    doc_freq = defaultdict(int)
    for document in corpus:
        for word in set(document) :
            doc_freq[word] +=1

    for word , count in doc_freq.items():
        idf_dict[word] = math.log((N+1) / (count +1)) + 1
    return idf_dict

def compute_tfidf(corpus):
    tokenized_corpus = [tokenize_text(doc) for doc in corpus]

    tf_documents = [compute_tf(doc) for doc in tokenized_corpus]

    idf_scores = compute_idf(tokenized_corpus)

    tfidf_matrix = []
    for i , doc_tf in enumerate(tf_documents):
        tfidf_vector = {}
        for word , tf in doc_tf.items():
            tfidf_vector[word] = tf* idf_scores.get(word,0)
        tfidf_matrix.append(tfidf_vector)

    return tfidf_matrix , tf_documents, idf_scores , tokenized_corpus
my_documents = ["The car is driven on the road","The truck is driven on the road","The car and the truck are vehicles"]

tfidf_result, tf_scores, idf_scores , tokenized_corpus = compute_tfidf(my_documents)

print("\n--- Tokenized Corpus ---")
for i , doc in enumerate(tokenized_corpus):
    print(f"Document {i+1} : {doc}")

print("\n--- Term Frequencies (TF) per Document---")
for i ,tf_dict in enumerate(tf_scores):
    print(f"Document {i+1}:")
    for word , score in tf_dict.items():
        print(f" {word}: {score:.4f}")

print("\n--- Inverse Document Frequencies (IDF)---")
for word , score in idf_scores.items():
    print(f" {word} : {score:.4f}")

print("\n--- TF_IDF Scores per Document ---")
for i, tfidf_vector in enumerate(tfidf_result):
    print(f"Document {i+1}")

    sorted_tfidf = sorted(tfidf_vector.items(), key=lambda item: item[1], reverse=True)
    for word, score in sorted_tfidf:
        print(f" {word}: {score:.4f}")