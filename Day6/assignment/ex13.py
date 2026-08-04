import nltk
import string
from nltk.util import ngrams
from collections import Counter

# Download tokenizer (Run only once)
nltk.download('punkt')
nltk.download('punkt_tab')

# -----------------------------
# Step 1: Dataset
# -----------------------------

text = """
Artificial Intelligence is transforming healthcare.
Smart cities use AI to improve transportation.
Machine learning helps doctors diagnose diseases.
Education becomes smarter with virtual classrooms.
Agriculture uses drones and sensors.
Space exploration is becoming more advanced.
Fantasy stories contain dragons and magic.
History teaches us about ancient civilizations.
Technology changes the modern world.
Environment protection is important for future generations.
"""

# -----------------------------
# Step 2: Preprocessing
# -----------------------------

# Convert to lowercase
text = text.lower()

# Remove punctuation
text = text.translate(str.maketrans('', '', string.punctuation))

# Tokenize
tokens = nltk.word_tokenize(text)

# -----------------------------
# Step 3: Generate N-grams
# -----------------------------

unigrams = list(ngrams(tokens, 1))
bigrams = list(ngrams(tokens, 2))
trigrams = list(ngrams(tokens, 3))

# -----------------------------
# Step 4: Display First 30
# -----------------------------

print("First 30 Unigrams")
print(unigrams[:30])

print("\nFirst 30 Bigrams")
print(bigrams[:30])

print("\nFirst 30 Trigrams")
print(trigrams[:30])

# -----------------------------
# Step 5: Frequency Count
# -----------------------------

uni_freq = Counter(unigrams)
bi_freq = Counter(bigrams)
tri_freq = Counter(trigrams)

print("\nTop 20 Unigrams")
print(uni_freq.most_common(20))

print("\nTop 20 Bigrams")
print(bi_freq.most_common(20))

print("\nTop 20 Trigrams")
print(tri_freq.most_common(20))

# -----------------------------
# Step 6: Comparison
# -----------------------------

print("\nComparison")
print("Unigrams contain single words.")
print("Bigrams contain two-word context.")
print("Trigrams contain three-word context and capture better meaning.")