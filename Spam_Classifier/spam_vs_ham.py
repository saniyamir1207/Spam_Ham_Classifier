import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')
print("Dataset loaded...\n")

# Select required columns
data = data[['Label', 'Message']]    
data.columns = ['Label','Message']
#data = data.rename(columns={'v1': 'label', 'v2': 'message'})


#print(data.head())     # data.head() helps to show first 5 data in spam dataset.

# Convert labels (spam=1, ham=0)
encoder = LabelEncoder()
data['Label'] = encoder.fit_transform(data['Label'])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['Message'], data['Label'], test_size=0.2, random_state=42
)

# Tokenize message
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Padding
max_len = 100
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len)
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len)

# Build Model
model = Sequential()
model.add(Embedding(input_dim=5000, output_dim=64))
model.add(LSTM(64))
model.add(Dropout(0.5))
#model.add(LSTM(32))
#model.add(Dropout(0.5))
#model.add(LSTM(16))
#model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))

# Compile Model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

#model.summary()  This helps to show dimensions and model summary

# Train Model
history = model.fit(X_train_pad, y_train, epochs=50, batch_size=32, validation_split=0.2)   #increase epoch and batch size for more intelligent outcomes

# Evaluate
loss, accuracy = model.evaluate(X_test_pad, y_test)
print("\nAccuracy:", accuracy)

# Prediction Function
def predict_spam(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)
    prediction = model.predict(padded)

    if prediction[0][0] > 0.5:
        return "Spam"
    else:
        return "Ham"

# Test
txt=input("Enter Email headline: ")
print()
output= predict_spam(txt)
print("\nThe email is:",output)
