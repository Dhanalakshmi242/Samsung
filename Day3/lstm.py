#What is LSTM
#lstm(Long Short Term Memory)is a type of Recurrent Neural Network (RNN)designed to process sequential data such as text,
# speech,and time-series data.Unlike a traditional RNN , an LSTM can remember 
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

texts = ["I love AI",
         "AI is amazing",
         "I hate bugs",
         "Deep learning is powerful"]

labels = np.array([1,1,0,1])

#Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)

#Convert text to sequences
sequences = tokenizer.texts_to_sequences(texts)

#Padding
X = pad_sequences(sequences,maxlen=5)

#Cuild model
model = Sequential([Embedding(input_dim=len(tokenizer.word_index)+ 1,output_dim=16,input_length=5),LSTM(32),
                    Dense(1,activation='sigmoid')])

#Compile
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

#Train
model.fit(X,labels,epochs=10,verbose=1)
