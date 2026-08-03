import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Dataset
data = [
    ("This movie is fantastic and I love it", 1),
    ("What a terrible film, I hated it", 0),
    ("A really great performance", 1),
    ("So boring, I fell asleep", 0),
    ("Absolutely brilliant acting", 1),
    ("Not worth the money", 0),
    ("Highly recommended", 1),
    ("Could have been better", 0)
]

# Separate sentences and labels
sentences = [item[0] for item in data]
labels = np.array([item[1] for item in data])

# Tokenization
tokenizer = Tokenizer(num_words=100, oov_token="<unk>")
tokenizer.fit_on_texts(sentences)

word_sequences = tokenizer.texts_to_sequences(sentences)
word_index = tokenizer.word_index

print("Word Index (first 10):")
print(list(word_index.items())[:10])

print("\nOriginal Sequences:")
print(word_sequences)

# Padding
max_len = max(len(seq) for seq in word_sequences)

padded_sequences = pad_sequences(
    word_sequences,
    maxlen=max_len,
    padding='post'
)

print("\nPadded Sequences:")
print(padded_sequences)

# Build Model
model = Sequential([
    Embedding(input_dim=len(word_index) + 1,
              output_dim=16,
              input_length=max_len),
    LSTM(32),
    Dense(1, activation='sigmoid')
])

# Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display Model Summary
model.summary()

# Train Model
print("\nTraining the model...")

history = model.fit(
    padded_sequences,
    labels,
    epochs=10,
    verbose=1
)

print(f"\nTraining finished.")
print(f"Final Accuracy: {history.history['accuracy'][-1]:.4f}")