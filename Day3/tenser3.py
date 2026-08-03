import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Sample Text
texts_keras = [
    "Keras is a powerful deep learning library",
    "Word embedding are crucial for NLP tasks",
    "Deep learning models can understand natural language"
]

# Tokenization
tokenizer_keras = Tokenizer(num_words=None, oov_token="<unk>")
tokenizer_keras.fit_on_texts(texts_keras)

word_index_keras = tokenizer_keras.word_index
vocab_size = len(word_index_keras) + 1

sequences_keras = tokenizer_keras.texts_to_sequences(texts_keras)

print("Original text sequences:", sequences_keras)
print("Word index:", word_index_keras)

# Padding
max_len_keras = max(len(seq) for seq in sequences_keras)

padded_sequences_keras = pad_sequences(
    sequences_keras,
    maxlen=max_len_keras,
    padding='post'
)

print(f"\nMax sequence length: {max_len_keras}")
print("Padded sequences:")
print(padded_sequences_keras)

# Embedding Layer
embedding_dim = 50

model_embedding = Sequential()

model_embedding.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim
    )
)

model_embedding.compile(
    optimizer='rmsprop',
    loss='mse'
)

model_embedding.summary()

# Get embedding output
input_sequence = np.array([padded_sequences_keras[0]])

embedded_output = model_embedding.predict(input_sequence)

print("\nInput sequence shape:", input_sequence.shape)
print("Embedded output shape:", embedded_output.shape)

print("\nEmbedding for first word:")

first_word_embedding = embedded_output[0, 0, :]

print("Word:", tokenizer_keras.index_word[input_sequence[0, 0]])
print("First 5 values:", first_word_embedding[:5])

print("\nThis demonstrates how the Keras Embedding layer converts each integer token into a dense vector representation.")