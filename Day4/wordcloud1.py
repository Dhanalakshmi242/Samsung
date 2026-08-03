from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Sample text
text_nlp = " ".join([
    "I love AI",
    "AI is amazing",
    "I hate bugs",
    "Deep learning is powerful"
])

# Create Word Cloud
wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(text_nlp)

# Display Word Cloud
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of NLP Text")
plt.show()