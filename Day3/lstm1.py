from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Sample text
texts = [
    "I love machine learning",
    "Deep learning is powerful",
    "Machine learning is amazing"
]

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)

word_index = tokenizer.word_index
vocab_size = len(word_index) + 1

# Convert text to sequences
sequences = tokenizer.texts_to_sequences(texts)

# Padding
max_len_keras = max(len(seq) for seq in sequences)
padded = pad_sequences(sequences, maxlen=max_len_keras, padding="post")

# Model
embedding_dim = 50

model_lstm = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim),
    LSTM(64),
    Dense(1, activation="sigmoid")
])

model_lstm.build(input_shape=(None, max_len_keras))

model_lstm.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model_lstm.summary()