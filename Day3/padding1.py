#Padding is the process of adding extra values(usually )s)to shorter text sequences so that all sequences have the same length.
#Neural networks such as LSTM,GRU,CNN,and Transformers require input sequences to have a fixed length.
#Definition : Padding is the technique of making all input sequences the same length by adding a special padding value(typically )) to shorter sequences.
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.preprocessing.sequence import pad_sequences

sequences=[[1,2,3],[4,5],[6,7,8]]
padded = pad_sequences(sequences,maxlen=5)
model = Sequential()
model.add(Embedding(input_dim=20,output_dim=8,input_length=5,mask_zero=True))
print(padded)
