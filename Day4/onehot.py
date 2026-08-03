#One Hot Encoding for Text
#One hot encoding is another common method to convert categorical data, including words in text , into a numerical format suitable for machine learning algorithm
#In one hot encoding , each unique word is represented as a binary vector where a '1' indicates the presence of the word and '0' indicates its absence.
#The length of this vector is equal to the total number of unique words in the vocabulary.
#While simple and effective for smaller vocabularies,it can lead to very high-dimensional sparse vectors for large vocabularies, which can be computationallly expensive and may suffer from the 'curse of dimensionality'


from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np

#Initalize the Tokenizer
#We'll use the entire vocabulary for one-hot encoding without limiting num_words 
corpus_ohe = ["Natural Language Processing is a powerful tool", "Machine learning is a subset of artifical intelligence","NLP and Machine Learning are related fields"]

#Fit the tokenizer on the corpus to build thw word index
tokenizer_ohe = Tokenizer()
tokenizer_ohe.fit_on_texts(corpus_ohe)

#Get the word index(mapping words to integers)
word_index_ohe = tokenizer_ohe.word_index
print(f"\n Word Index for One-Hot Encoding :\n{word_index_ohe}")
print(f"Vocabulary size:{len(word_index_ohe)}\n")

one_hot_matrix = tokenizer_ohe.texts_to_matrix(corpus_ohe,mode='binary')

print("One-Hot Encoded Representation for the corpus(first 5 columns of each row):")
one_hot_results_word_by_word = []
max_index = len(word_index_ohe)

for text in corpus_ohe:
    words_in_text = [word_index_ohe.get(word,0) for word in text.lower().split()]
    vectors_for_text = []
    for idx in words_in_text:
        if idx!=0:
            one_hot_vector = np.zeros(max_index +1)
            one_hot_vector[idx] = 1
            vectors_for_text.append(one_hot_vector)
    one_hot_results_word_by_word.append(vectors_for_text)

print("One Hot Encoded Representation fo each word in corpus_ohe :")
for i , text_vectors in enumerate(one_hot_results_word_by_word):
    print(f"\n--- Sentence {i+1} --- (Original : '{corpus_ohe[i]})")

    original_words_sentence = corpus_ohe[i].lower().split()
    for j, word_vector in enumerate(text_vectors):
        word = original_words_sentence[j]

        word_idx = word_index_ohe[word]
        print(f"Word: '{word}' (index: {word_idx}) -> Vector (partial): {word_vector[1:6]}... (shape: {word_vector.shape})")