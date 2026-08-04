from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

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

tokenizer=Tokenizer(num_words=100,oov_token="<OOV>")
tokenizer.fit_on_texts(prompts)
sequences = tokenizer.texts_to_sequences(prompts)
max_len = max(len(seq) for seq in sequences)
pre_padded = pad_sequences(
    sequences,
    maxlen=max_len,
    padding='pre'
)
post_padded = pad_sequences(
    sequences,
    maxlen=max_len,
    padding='post'
)
print("="*100)

for i in range(len(prompts)):
    print(f"\nPrompt {i+1}")
    print("Original Prompt:")
    print(prompts[i])

    print("\nInteger Sequence:")
    print(sequences[i])

    print("\nPre-Padded Sequence:")
    print(pre_padded[i])

    print("\nPost-Padded Sequence:")
    print(post_padded[i])

    print("-"*100)
    print("\nVocabulary Size:",len(tokenizer.word_index))
    print("Maximum Sequence Length:",max_len)

    print("\n=======COMPARISON=======")

   