import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Sample Dataset
# -----------------------------
texts = [
    "AI is transforming the future",
    "Machine learning is powerful",
    "Deep learning improves AI",
    "Robots use artificial intelligence",
    "Technology is changing the world",
    "Smart cities use AI"
]

# Dummy labels
labels = np.array([1, 1, 1, 0, 0, 1])

# -----------------------------
# Tokenization
# -----------------------------
tokenizer = Tokenizer(oov_token="<UNK>")
tokenizer.fit_on_texts(texts)

# Vocabulary
word_index = tokenizer.word_index
vocab_size = len(word_index) + 1

print("Vocabulary Size:", vocab_size)

# -----------------------------
# Convert Text to Sequences
# -----------------------------
sequences = tokenizer.texts_to_sequences(texts)

print("\nInteger Sequences:")
print(sequences)

# -----------------------------
# Padding
# -----------------------------
max_len = max(len(seq) for seq in sequences)

padded_sequences = pad_sequences(
    sequences,
    maxlen=max_len,
    padding="post"
)

print("\nMaximum Sequence Length:", max_len)

# -----------------------------
# Build Model
# -----------------------------
embedding_dim = 8

model = Sequential([
    Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_len
    ),

    GlobalAveragePooling1D(),

    Dense(1, activation="sigmoid")
])

# -----------------------------
# Compile
# -----------------------------
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Model Summary
# -----------------------------
model.summary()

# -----------------------------
# Train
# -----------------------------
model.fit(
    padded_sequences,
    labels,
    epochs=50,
    verbose=0
)

# -----------------------------
# Get Embedding Matrix
# -----------------------------
embedding_matrix = model.layers[0].get_weights()[0]

print("\nEmbedding Matrix Shape:")
print(embedding_matrix.shape)

print("\nLearned Embedding Vectors:\n")

for word, index in word_index.items():
    print(f"{word:15} -> {embedding_matrix[index]}")