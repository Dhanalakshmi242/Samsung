from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# ---------------------------------------------------
# Dataset
# ---------------------------------------------------

prompts = [
    "Create a futuristic smart city with flying cars during sunset.",
    "Design an AI powered robot helping doctors in a modern hospital.",
    "Generate a magical fantasy forest with glowing trees and unicorns.",
    "Create an educational classroom using virtual reality technology.",
    "Show astronauts exploring Mars with advanced space technology.",
    "Design a sustainable agriculture farm using AI powered drones.",
    "Generate an underwater city with beautiful blue lighting.",
    "Create a historical ancient kingdom with kings and warriors.",
    "Design a cyberpunk street at night with neon lights.",
    "Illustrate an intelligent humanoid robot teaching students."
]

# ---------------------------------------------------
# Create DTM
# ---------------------------------------------------

vectorizer = CountVectorizer()

dtm = vectorizer.fit_transform(prompts)

terms = vectorizer.get_feature_names_out()

dtm_df = pd.DataFrame(
    dtm.toarray(),
    columns=terms,
    index=[f"Document {i+1}" for i in range(len(prompts))]
)

print("="*70)
print("DOCUMENT TERM MATRIX")
print("="*70)

print(dtm_df)

# ---------------------------------------------------
# Create TDM
# ---------------------------------------------------

tdm_df = dtm_df.transpose()

print("\n")
print("="*70)
print("TERM DOCUMENT MATRIX")
print("="*70)

print(tdm_df)

# ---------------------------------------------------
# Shapes
# ---------------------------------------------------

print("\nDTM Shape :", dtm_df.shape)

print("TDM Shape :", tdm_df.shape)

# ---------------------------------------------------
# First 10 Rows
# ---------------------------------------------------

print("\n")
print("="*70)
print("First 10 Rows of DTM")
print("="*70)

print(dtm_df.head(10))

print("\n")
print("="*70)
print("First 10 Rows of TDM")
print("="*70)

print(tdm_df.head(10))

# ---------------------------------------------------
# Most Frequent Words
# ---------------------------------------------------

frequency = dtm_df.sum(axis=0)

top20 = frequency.sort_values(
    ascending=False
).head(20)

print("\n")
print("="*70)
print("Top 20 Frequent Words")
print("="*70)

print(top20)

# ---------------------------------------------------
# Document with Highest AI Frequency
# ---------------------------------------------------

if "ai" in dtm_df.columns:

    ai_column = dtm_df["ai"]

    max_doc = ai_column.idxmax()

    print("\nHighest frequency of 'AI' found in")

    print(max_doc)

    print("Frequency :", ai_column.max())

else:

    print("\nWord 'AI' not found.")

# ---------------------------------------------------
# DTM vs TDM
# ---------------------------------------------------

print("\n")
print("="*70)
print("Comparison")
print("="*70)

print("""
DTM
----
Rows    -> Documents
Columns -> Terms

TDM
----
Rows    -> Terms
Columns -> Documents

Applications of DTM
-------------------
1. Text Classification
2. Sentiment Analysis
3. Spam Detection
4. Clustering

Applications of TDM
-------------------
1. Word Frequency Analysis
2. Information Retrieval
3. Keyword Extraction
4. Topic Modeling
""")