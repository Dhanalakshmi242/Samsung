from tensorflow.keras.preprocessing.text import Tokenizer

# -----------------------------
# Sample Text Corpus
# -----------------------------
corpus_ie = [
    "the quick brown fox jumps over the lazy dog",
    "the dog barks loudly at the cat",
    "the cat sleeps peacefully on the mat"
]

# -----------------------------
# Initialize Tokenizer
# -----------------------------
tokenizer_ie = Tokenizer(num_words=10, oov_token="<UNK>")
tokenizer_ie.fit_on_texts(corpus_ie)

# -----------------------------
# Display Word Index
# -----------------------------
print("\nWord Index:")
print(tokenizer_ie.word_index)

# -----------------------------
# Convert Text to Integer Sequences
# -----------------------------
example_sequences_ie = tokenizer_ie.texts_to_sequences(corpus_ie)

print("\nEncoded Sequences:")
for seq in example_sequences_ie:
    print(seq)

# -----------------------------
# Reverse Mapping
# -----------------------------
index_word_ie = tokenizer_ie.index_word

print("\nIndex-to-Word Mapping (First 20 Items):")
print(list(index_word_ie.items())[:20])

# -----------------------------
# Decode First Sequence
# -----------------------------
example_sequence = example_sequences_ie[0]

print("\nOriginal Integer Sequence:")
print(example_sequence)

decoded_words = [
    index_word_ie.get(i, "?")
    for i in example_sequence
]

print("\nDecoded Words:")
print(decoded_words)

print("\nDecoded Sentence:")
print(" ".join(decoded_words))

# -----------------------------
# Test with a New Sentence
# -----------------------------
new_sentence = "A very fast fox raced past"

new_sequence_ie = tokenizer_ie.texts_to_sequences([new_sentence])

print("\nNew Sentence:")
print(new_sentence)

print("\nEncoded New Sentence:")
print(new_sequence_ie[0])

decoded_OOV = [
    index_word_ie.get(i, "?")
    for i in new_sequence_ie[0]
]

print("\nDecoded New Sentence:")
print(" ".join(decoded_OOV))