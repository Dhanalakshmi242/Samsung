from tensorflow.keras.preprocessing.text import Tokenizer, one_hot
import numpy as np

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

tokenizer=Tokenizer()
tokenizer.fit_on_texts(prompts)
word_index = tokenizer.word_index
print("="*60)
print(word_index)
print("\nVocabulary Size:",len(word_index))
sequences = tokenizer.texts_to_sequences(prompts)
print("\nInteger Representation\n")
for i , seq in enumerate(sequences):
    print(f"Sentence{i+1}")
    print(seq)

    print("\n")
    print("="*60)
    print("Manual One-Hot Encoding")
    print("="*60)
    vocab_size = len(word_index)
    selected_words = ["ai","robot","city","technology","smart"]
    for word in selected_words:
        if word in word_index:
            vector = np.zeros(vocab_size)
            index = word_index[word]-1
            vector[index]=1
            print(f"\nWord : {word}")
            print("Integer Index:",word_index[word])
            print("One-Hot Vector:")
            print(vector.astype(int))
        else:
            print(f"\n'{word}' not found in vocabulary.")

        #5.Keras one_hot() Encoding
        print("\n")
        print("="*60)
        print("Keras one_hot() Encoding")
        print("="*60)
        for sentence in prompts:
            encoded = one_hot(sentence,n=100)
            print("\n Sentence:")
            print(sentence)
            print("Encoded:")
            print(encoded)

            #6.Comparison
            print("\n")
            print("="*60)
            print("Comparison")
            print("="*60)
            