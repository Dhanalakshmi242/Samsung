#N_Gram Language Model Prediction
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')   # Required for newer NLTK versions
import nltk
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
from collections import defaultdict, Counter

text_ngram = "I am learning Natural Language Processing . Natural Language Processing is a fascinating field "
#Tokenize the text into words
words_ngram = word_tokenize(text_ngram.lower())
print(f"Tokenized words: {words_ngram}\n")

#Generate Unigrams(1-grams)
unigrams = list(ngrams(words_ngram,1))
print(f"Unigrams (first 5): {unigrams[:5]}...")
#Generate Bigrams(2-grams)
bigrams = list(ngrams(words_ngram,2))
print(f"Bigrams (first 5): {bigrams[:5]}...")
#Generate trigrams(3-grams)
trigrams = list(ngrams(words_ngram,3))
print(f"Trigrams (first 5): {trigrams[:5]}...")

#Calculate bigram frequencies
bigram_counts = Counter(bigrams)
print(f"\nBigram Counts: {bigram_counts}\n")

#Calculate Unigram frequency
unigram_word_counts = Counter(unigrams)
unigram_word_counts = Counter([word[0] for word in unigrams])
print(f"Unigram Word Counts: {unigram_word_counts}\n")

#Build a dictionary to store probabilites for next word prediction
#For each word, store a dictionary of possible next words and their probabilities
bigram_probabilities = defaultdict(lambda: defaultdict(float))
for (word1,word2), count in bigram_counts.items():
    bigram_probabilities[word1][word2] = count/unigram_word_counts[word1]
print("Bigram probabilites (sample):")
for word,next_words_probs in list(bigram_probabilities.items())[:3]:
    print(f" '{word}':")
    for next_word,prob in list(next_words_probs.items())[:3]:
        print(f" '{next_word}': {prob:.4f}")

#Function to predict the next word
def predict_next_word(current_word,model=bigram_probabilities):
    if current_word in model:
        possible_next_words = model[current_word]
        if possible_next_words:
            predicted_word = max(possible_next_words,key=possible_next_words.get)
            return predicted_word
    return None
print("\n--- Next Word Prediction Examples---")
word_to_predict = "language"
predicted= predict_next_word(word_to_predict)
print(f"Given '{word_to_predict}',the next predicted word is : '{predicted}'")
word_to_predict = "fascinating"
predicted = predict_next_word(word_to_predict)
print(f"Given '{word_to_predict}', the next predicted word is: '{predicted}'")


