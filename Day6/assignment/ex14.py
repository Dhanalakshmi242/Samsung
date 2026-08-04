import nltk
import string
from nltk.util import bigrams
from collections import defaultdict, Counter

# Download tokenizer (Run only once)
nltk.download('punkt')
nltk.download('punkt_tab')

# -----------------------------
# Step 1: Dataset
# -----------------------------

sentences = [
    "Create a futuristic smart city with flying cars",
    "Create a virtual reality classroom",
    "Generate a magical fantasy forest",
    "Generate a beautiful underwater city",
    "Use artificial intelligence in healthcare",
    "Use drones for smart agriculture",
    "Show astronauts exploring Mars",
    "Show robots helping doctors",
    "Highly advanced technology improves education",
    "Highly secure smart banking system"
]

# -----------------------------
# Step 2: Preprocessing
# -----------------------------

tokens = []

for sentence in sentences:

    sentence = sentence.lower()

    sentence = sentence.translate(str.maketrans('', '', string.punctuation))

    words = nltk.word_tokenize(sentence)

    tokens.extend(words)

# -----------------------------
# Step 3: Build Bigram Model
# -----------------------------

model = defaultdict(Counter)

for w1, w2 in bigrams(tokens):
    model[w1][w2] += 1

# -----------------------------
# Step 4: Convert Counts to Probabilities
# -----------------------------

probabilities = {}

for word in model:

    total = sum(model[word].values())

    probabilities[word] = {}

    for next_word in model[word]:

        probabilities[word][next_word] = model[word][next_word] / total

# -----------------------------
# Step 5: Next Word Prediction
# -----------------------------

def predict_next(phrase):

    words = phrase.lower().split()

    last_word = words[-1]

    if last_word not in model:
        print("\nPhrase:", phrase)
        print("No prediction available.")
        return

    predictions = model[last_word].most_common(5)

    print("\nPhrase:", phrase)

    print("Top 5 Predictions")

    for word, count in predictions:

        print(word, " Probability:", round(probabilities[last_word][word],3))

# -----------------------------
# Step 6: Test Given Phrases
# -----------------------------

predict_next("Create a")

predict_next("Generate a")

predict_next("Use")

predict_next("Show")

predict_next("Highly")

# -----------------------------
# Step 7: Additional Testing
# -----------------------------

predict_next("Artificial")

predict_next("Smart")

predict_next("Virtual")