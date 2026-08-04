import pandas as pd
import string

# Machine Learning Libraries
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Step 1: Create Dataset
# -----------------------------

prompts = [
    "Create a futuristic smart city with flying cars.",
    "Design an AI powered robot for hospitals.",
    "Generate a magical fantasy forest with unicorns.",
    "Create a virtual reality classroom.",
    "Show astronauts exploring Mars.",
    "Design a smart farming system using drones.",
    "Generate an underwater world with glowing fishes.",
    "Ancient kings fighting in historical battles.",
    "Develop a modern computer processor.",
    "Protect forests using green technology."
]

labels = [
    "Smart Cities",
    "Artificial Intelligence",
    "Fantasy",
    "Education",
    "Space",
    "Agriculture",
    "Environment",
    "History",
    "Technology",
    "Environment"
]

df = pd.DataFrame({
    "Prompt": prompts,
    "Category": labels
})

# -----------------------------
# Step 2: Preprocessing
# -----------------------------

stop_words = [
    "a","an","the","with","for","to","of","and",
    "using","in","on","is"
]

def preprocess(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove stop words
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

df["Clean_Text"] = df["Prompt"].apply(preprocess)

# -----------------------------
# Step 3: Bag of Words
# -----------------------------

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(df["Clean_Text"])

y = df["Category"]

# -----------------------------
# Step 4: Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# -----------------------------
# Step 5: Train Naive Bayes
# -----------------------------

model = MultinomialNB()

model.fit(X_train, y_train)

# -----------------------------
# Step 6: Evaluation
# -----------------------------

y_pred = model.predict(X_test)

print("Accuracy Score")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# -----------------------------
# Step 7: Predict New Prompts
# -----------------------------

new_prompts = [

    "Generate an AI doctor for medical diagnosis.",

    "Create a city with smart traffic signals.",

    "Show a rocket landing on the moon."

]

new_clean = [preprocess(text) for text in new_prompts]

new_features = vectorizer.transform(new_clean)

predictions = model.predict(new_features)

print("\nPredictions")

for prompt, category in zip(new_prompts, predictions):
    print(prompt, " --> ", category)