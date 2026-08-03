#N-gram Language Models
#An n-gram is a contiguous sequence of n items from a given sample of text or speech.
#items can be phonemes,syllables,letters,words or base pairs according to the application.
# N-gram models are a fundamental concept in statictical natural language processing used for tasks like predicting the next
#  word in a sequence,spell checking and speech recognition.
#Unigram(1-gram) : A Single word
#Bigram(2-gram) : A Sequence of two words.
#Trigram(3-gram):A Sequence of three words.
#An n-gram language model estimates the probability of a word given in the previous n-1 words.
#Uses Markov Chain property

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
