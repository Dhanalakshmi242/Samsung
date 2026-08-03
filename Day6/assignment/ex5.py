from tensorflow.keras.preprocessing.text import Tokenizer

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

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(prompts)
sequences = tokenizer.texts_to_sequences(prompts)
index_word = tokenizer.index_word
print("Index to word Mapping")
for index, word in list(index_word.items())[:20]:
    print(index, "->",word)

print("\n Original Integer Sequence")
print(sequences[0])
decoded = [index_word.get(i,"?") for i in sequences[0]]
print("\n Decoded Sentence")
print(" ".join(decoded))