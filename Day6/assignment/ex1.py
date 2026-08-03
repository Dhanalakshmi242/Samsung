from wordcloud import WordCloud
import matplotlib.pyplot as plt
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
text = " ".join(prompts)
wordcloud = WordCloud(
    width=900,
    height = 450,
    background_color="white"
).generate(text)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud,interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of Generative Ai Prompts")
plt.show()
