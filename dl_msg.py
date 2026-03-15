import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
df = pd.read_csv('/content/dl_reply_dataset.csv')

def clean_text(text):
  text=text.lower()
  text=re.sub(r"[^a-zA-Z]","",text)
  return text
df['message']=df['message'].apply(clean_text)

X=df['message']
y=df['reply_required']

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(max_features=150)

x_train_tfid = vectorizer.fit_transform(x_train).toarray()
x_test_tfid = vectorizer.transform(x_test).toarray()

x_train_lstm = x_train_tfid.reshape(x_train_tfid.shape[0],x_train_tfid.shape[1],1)

x_test_lstm = x_test_tfid.reshape(x_test_tfid.shape[0],x_test_tfid.shape[1],1)

model = Sequential([
    LSTM(64,input_shape=(x_train_lstm.shape[1],1)),
    Dropout(0.2),
    Dense(1,activation='sigmoid')
])

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'])
model.summary()

model.fit(x_train_lstm,y_train,epochs=8,
    batch_size=32,
    validation_split=0.2)

from sklearn.metrics import accuracy_score, classification_report

y_pred = (model.predict(x_test_lstm) > 0.5)

# Preprocess the new message for prediction
new_message = "this review is goood"
cleaned_message = clean_text(new_message) # Use the same clean_text function

# Vectorize the cleaned message using the same TF-IDF vectorizer
# The vectorizer expects an iterable (list) of strings, even for a single message
vectorized_message = vectorizer.transform([cleaned_message]).toarray()

# Reshape the vectorized message to match the LSTM input shape
# Expected shape is (batch_size, sequence_length, features) -> (1, num_features, 1)
reshaped_message = vectorized_message.reshape(1, vectorized_message.shape[1], 1)

y_pred1 = model.predict(reshaped_message)
print(y_pred1)
print("Accuarcy:", accuracy_score(y_test,y_pred))
print("classication_report",classification_report(y_test,y_pred))