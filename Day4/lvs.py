#Limiting Vocabulary Size with num_words
#The num_words parameter in Tokenizer allows you to specify the max number of most frequent words to keep.

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#Sample text corpus
corpus_limited = ["the quick brown fox jumps over the lazy dog", "the dog barks loudly at the cat","the cat slepps peacefully on the mat"]

#Initialize tokenizer with a limited vocabulary size(eg : top 5 words + OOV token the OOV token accounts for one of the indices
tokenizer_limited = Tokenizer(num_words=6 , oov_token="<unk>")
tokenizer_limited.fit_on_texts(corpus_limited)

#Display the limited word index
print(f"\nLimited Word Index (num_words=6):\n{tokenizer_limited.word_index}")

#Convert text to sewuences of integer
sequneces_limited = tokenizer_limited.texts_to_sequences(corpus_limited)
print(f"\nInteger sequences with limited vocabulary:\n {sequneces_limited}")

new_sentence_limited = "A very fast raced past"
new_sequence_limited = tokenizer_limited.texts_to_sequences([new_sentence_limited])
print(f"\nNew sentence '{new_sentence_limited}' with limited vocabulary:\n {new_sequence_limited}")