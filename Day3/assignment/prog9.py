import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Dataset
# -----------------------------
texts = [
    "Smart traffic management using AI",
    "Online learning improves education",
    "Doctors use AI for disease prediction",
    "Mars mission launched successfully",
    "Farmers use drones for agriculture",
    "Save forests to protect environment",
    "Magic dragons protect the kingdom",
    "Artificial intelligence changes industries",
    "The Mughal Empire ruled India",
    "Flying cars in futuristic cities"
]

# Categories
labels = [
    "Smart Cities",
    "Education",
    "Healthcare",
    "Space",
    "Agriculture",
    "Environment",
    "Fantasy",
    "Artificial Intelligence",
    "History",
    "Science Fiction"
]

# -----------------------------
# Convert labels to integers
# -----------------------------
label_names = sorted(list(set(labels)))

label_to_index = {label:i for i, label in enumerate(label_names)}

index_to_label = {i:label for label,i in label_to_index.items()}

y = np.array([label_to_index[label] for label in labels])

# -----------------------------
# Tokenization
# -----------------------------
tokenizer = Tokenizer(oov_token="<UNK>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

max_len = max(len(seq) for seq in sequences)

X = pad_sequences(
    sequences,
    maxlen=max_len,
    padding="post"
)

vocab_size = len(tokenizer.word_index) + 1

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Build Model
# -----------------------------
model = Sequential()

model.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=16,
        input_length=max_len
    )
)

model.add(LSTM(32))

model.add(Dense(16, activation="relu"))

model.add(
    Dense(
        len(label_names),
        activation="softmax"
    )
)

# -----------------------------
# Compile
# -----------------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Summary
# -----------------------------
model.summary()

# -----------------------------
# Train
# -----------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    validation_data=(X_test, y_test),
    verbose=1
)

# -----------------------------
# Evaluate
# -----------------------------
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", accuracy)
print("Test Loss:", loss)

# -----------------------------
# Prediction
# -----------------------------
# -----------------------------
# Take input from user
# -----------------------------
new_text = [input("Enter a sentence: ")]

# Convert text to sequence
new_seq = tokenizer.texts_to_sequences(new_text)

# Pad sequence
new_pad = pad_sequences(
    new_seq,
    maxlen=max_len,
    padding="post"
)

# Predict
prediction = model.predict(new_pad)

predicted_class = np.argmax(prediction)

# Print category
print("\nPredicted Category:", index_to_label[predicted_class])