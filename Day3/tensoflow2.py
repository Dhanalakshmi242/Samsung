import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Sample Text
sentences = [
    "I love machine learning",
    "Deep learning is powerful",
    "Machine learning is amazing"
]

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)

padded = pad_sequences(sequences, maxlen=5, padding='post')

# Model
model = Sequential()

model.add(Embedding(input_dim=20, output_dim=8, input_length=5))

model.compile(
    optimizer='adam',
    loss='mse'
)

output = model.predict(padded)

print(output.shape)

#Training = Learns during task training