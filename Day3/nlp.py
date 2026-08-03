#NLP for Deep Learning Approch
#Deep learning models,particularly Recurrent Neural Networks(RNNs) like LSTMs and GRUs, 
# and more recently Trnsaformer architectures,have achieved state-of-the-art ressults in many NLP tasks.
# They can learn sequential dependencies in text data, making them powerful for tasks like sentiment analysis,machine translation,
# and text generation.
#Here we'll build a very simple LSTM model for binary text classification using tensorflow.keras

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense
import numpy as np


#(0 for negative , 1 for positive)
data=[("This movie is fantastic and I love it",1),
      ("what a terrible film, I hated it",0),
      ("A really great performance",1),
      ("So boring , I feel asleep",0),
      ("Absolutely brilliant acting",1),
      ("Not worth the money",0),
      ("Highly recommended",1),
      ("Could have been better",0)]

sentences = [item[0] for item in data]
labels = np.array([item[1] for item in data])

print("Sample Sentences:",sentences)
print("Corresponding Labels:",labels)