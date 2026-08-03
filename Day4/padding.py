
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Sample text corpus
corpus_limited = [
    "the quick brown fox jumps over the lazy dog",
    "the dog barks loudly at the cat",
    "the cat sleeps peacefully on the mat"
]

# Create tokenizer
tokenizer_limited = Tokenizer(num_words=6, oov_token="<UNK>")
tokenizer_limited.fit_on_texts(corpus_limited)

# Convert text to sequences
sequences_limited = tokenizer_limited.texts_to_sequences(corpus_limited)

print("Sequences:")
print(sequences_limited)
# Find the maximum sequence length
max_len_limited = max(len(seq) for seq in sequences_limited)

print(f"Maximum Sequence Length: {max_len_limited}")

# -----------------------------
# Post Padding
# -----------------------------
padded_sequences_limited = pad_sequences(
    sequences_limited,
    maxlen=max_len_limited,
    padding='post'
)

print("\nPadded Sequences (Post Padding):")
print(padded_sequences_limited)

# -----------------------------
# Pre Padding
# -----------------------------
padded_sequences_limited_pre = pad_sequences(
    sequences_limited,
    maxlen=max_len_limited,
    padding='pre'
)

print("\nPadded Sequences (Pre Padding):")
print(padded_sequences_limited_pre)