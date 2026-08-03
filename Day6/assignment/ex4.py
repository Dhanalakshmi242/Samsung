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

tokenizer = Tokenizer(
    num_words=15,
    oov_token = "<OOV>"
)
tokenizer.fit_on_texts(prompts)

print("Limited Vocabulary")
print(tokenizer.word_index)

sequences = tokenizer.texts_to_sequences(prompts)

print("\nSequences")

for seq in sequences:
    print(seq)

new_sentence = ["Create an AI robot in a smart city"]

print("\nNew Sentence Sequence")
print(tokenizer.texts_to_sequences(new_sentence))