# #Deeplearning frame work build with tensor flow it was designed by google for deep learning and neural networks
# Embedding Layer in keras is a trainable neural network layer that converts integer encoded words into dense vector representations(embeddings)
#Instead of manually creating Word2Vec or GloVe embedding layer learns the best word representations automatically during model training.
#Definition:An Embedding Layer is a lookup table that maps each word index to dense vector of fixed size.

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#Sample Text
texts=["I love machine learning",
         "Deep learning is powerful",
         "Machine learning is amazing"]

#Tokenization
tokenizer=Tokenizer()
tokenizer.fit_on_texts(texts)

#Convert text to sequences
sequences=tokenizer.texts_to_sequences(texts)

#Pad sequences
padded=pad_sequences(sequences,maxlen=5)

#Cuild model
model=Sequential([Embedding(input_dim=len(tokenizer.word_index)+1,
                            output_dim=16,input_length=5),LSTM(32),Dense(1,activation='sigmoid')])

model.summary()


#input_dim = Vocabulary size
#Output_dim = Embedding vector size(eg: 16,32,64,128)
#Input_length = Maximum sequence length
#mask_zero = Ignores padding token (0) during training
#trainable = Whether embeddings shuold be updated during training