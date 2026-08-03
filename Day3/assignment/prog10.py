from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Dataset
# -----------------------------
texts = [
    "Artificial intelligence is transforming healthcare",
    "Smart cities use AI for traffic management",
    "Online education improves learning",
    "Farmers use drones in agriculture",
    "Space missions explore Mars"
]

# -----------------------------
# Tokenization
# -----------------------------
tokenizer = Tokenizer(oov_token="<UNK>")
tokenizer.fit_on_texts(texts)

# -----------------------------
# Word Index
# -----------------------------
word_index = tokenizer.word_index

print("\nWord Index:\n")
print(word_index)

# -----------------------------
# Convert Text to Sequences
# -----------------------------
sequences = tokenizer.texts_to_sequences(texts)

print("\nTokenized Sequences:\n")

for i, seq in enumerate(sequences):
    print(f"{i+1}. {seq}")

# -----------------------------
# Maximum Sequence Length
# -----------------------------
max_len = max(len(seq) for seq in sequences)

print("\nMaximum Sequence Length:", max_len)

# -----------------------------
# Pre Padding
# -----------------------------
pre_padding = pad_sequences(
    sequences,
    maxlen=max_len,
    padding="pre"
)

# -----------------------------
# Post Padding
# -----------------------------
post_padding = pad_sequences(
    sequences,
    maxlen=max_len,
    padding="post"
)

# -----------------------------
# Display Results
# -----------------------------
print("\n===============================")
print("Comparison of Padding")
print("===============================\n")

for i in range(len(texts)):

    print("Original Prompt:")
    print(texts[i])

    print("\nTokenized Sequence:")
    print(sequences[i])

    print("\nPre-Padding:")
    print(pre_padding[i])

    print("\nPost-Padding:")
    print(post_padding[i])

    print("-"*60)