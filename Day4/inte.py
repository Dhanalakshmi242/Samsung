#Integer Encoding
#Integer encoding is a technique where each unique word in aa corpuse is assigned a unique integer.This allows text data to be represented numerically.

from tensorflow.keras.preprocessing.text import Tokenizer

#Sample text corpus
corpus_ie = ["Natural Language Processing is a fascinating field", "It combines computer science artificial intelligence and linguistics", "Deep learning models are also used in NLP"]

#Initialize the Tokenizer
#num_words : The maximum number of words to keep, based on word frequency.
#oov_token : (Out Of Vocubalary) if given , it will be added to word_index and used to replace out-of-vocabulary words during text_to_sequence calls.

tokenizer_ie = Tokenizer(num_words=None , oov_token="<unk>")

#fit the tokenizer on the corpus
#this builds the word index(mapping words to integers)
tokenizer_ie.fit_on_texts(corpus_ie)

#Get the word-to-integer mapping
word_index_ie = tokenizer_ie.word_index
print(f"\nword-to-integer mapping (first 20 items):\n {list(word_index_ie.items())[:20]}")

#Convert text to sequences of integers
sequences_ie = tokenizer_ie.texts_to_sequences(corpus_ie)
print(f"\nInteger sequences for the corpus :\n{sequences_ie}")

#Example with a new sentence
new_sentence_ie = "NLP is a exciting branch of AI"
new_sequence_ie = tokenizer_ie.texts_to_sequences([new_sentence_ie])
print(f"\nInteger sequence for new sentence '{new_sentence_ie}' : \n{new_sequence_ie}")

