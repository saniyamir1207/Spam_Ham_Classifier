import pandas as pd
import numpy as np
import tensorflow as tf
import nltk
import re
import os
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

from tensorflow.keras.callbacks import EarlyStopping        #It will stop early when its loss are very less 

from tensorflow.keras.optimizers import Adam                # It will optimize the performance of the model

# Download NLTK data (only first time)
try:
    nltk.download('punkt',quiet=True)
    nltk.download('stopwords',quiet=True)
    nltk.download('punkt_tab',quiet=True)
except Exception:
    pass

# Initialize NLP tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# Text Cleaning Function using NLTK
def clean_text(text):
    text = str(text).lower()
    
    # Remove numbers and punctuation
    text = re.sub(r'[^a-zA-Z0-9]', ' ', text)
    
    # Tokenize
    words = word_tokenize(text)
    
    # Remove stopwords and stem words
    words = [stemmer.stem(word) for word in words]
    
    return " ".join(words)


# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')
print("Dataset loaded...\n")

# Select required columns
data = data[['Category', 'Message']]
data.columns = ['Category', 'Message']

# Clean messages with NLTK
data['Message'] = data['Message'].apply(clean_text)

# Convert labels (spam=1, ham=0)
encoder = LabelEncoder()
data['Category'] = encoder.fit_transform(data['Category'])

spam = data[data['Category'] == 1]                      ###
ham = data[data['Category'] == 0].sample(len(spam), random_state=42)

data = pd.concat([spam, ham])
data = data.sample(frac=1, random_state=42)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['Message'], data['Category'], test_size=0.2, random_state=42
)

# Tokenize message
tokenizer = Tokenizer(num_words=8000, oov_token="<OOV>")    #more inteligent classification
tokenizer.fit_on_texts(X_train) ##

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Padding
max_len = 100
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len)
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len)

# Build Model
model = Sequential()

#model.add(Embedding(input_dim=60000, output_dim=64, input_length=max_len))  ## increase the input_dim as the dataset increases
#model.add(LSTM(64, return_sequences=True))
#model.add(Dropout(0.5))


model.add(Embedding(input_dim=8000, output_dim=64)) ##

model.add(LSTM(64))
model.add(Dropout(0.5))

model.add(Dense(32, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(1, activation='sigmoid'))

# Compile Model
model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.0005), metrics=['accuracy'])  ## Adam Best optimizer
early_stop=EarlyStopping(monitor='val_loss',patience=2,restore_best_weights=True) ## 

# Train Model
history = model.fit(
    X_train_pad,
    y_train,
    epochs=100,
    batch_size=64,
    validation_split=0.2,
    verbose=2,
    callbacks=[early_stop],
    #class_weight={0:1, 1:6}     ##
)

# Evaluate
loss, accuracy = model.evaluate(X_test_pad, y_test)
print("\nAccuracy:", accuracy)


# Prediction Function
def predict_spam(text):

    # Clean input text using same NLTK function
    text = clean_text(text)

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)
    prediction = model.predict(padded)

    print("\nSpam Probability:", prediction[0][0])

    if prediction[0][0] > 0.3: ##
        return "Spam"
    else:
        return "Ham"

# Test Input
while True:
    txt = input("\nEnter Email headline: ")

    if txt == "exit":
        break

    output = predict_spam(txt)
    print("The email is:", output)
    
