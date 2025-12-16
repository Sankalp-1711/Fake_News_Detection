import pandas as pd
import zipfile

zip_path = '/content/archive.zip'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('/content/')

true_df = pd.read_csv('/content/True.csv')
fake_df = pd.read_csv('/content/Fake.csv')

display(true_df)

display(fake_df)

import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(y="subject", palette="coolwarm", data=true_df).set_title('True News Subject Distribution')
plt.show()

sns.countplot(y="subject", palette="coolwarm", data=fake_df).set_title('Fake News Subject Distribution')
plt.show()

from wordcloud import WordCloud

real_titles = true_df.title
real_titles_ls = [text for text in real_titles]
# print(alls)
real_all_words = ' '.join(real_titles)
wordcloud_real = WordCloud(background_color='white',
    width= 800, height= 500,
    max_font_size = 180,
    collocations = False).generate(real_all_words)

plt.figure(figsize=(10,7))
plt.imshow(wordcloud_real, interpolation='bilinear')
plt.axis("off")
plt.show()

fake_titles = fake_df.title
fake_titles_ls = [text for text in fake_titles]
# print(alls)
fake_all_words = ' '.join(fake_titles)
wordcloud_fake = WordCloud(background_color='white',
    width= 800, height= 500,
    max_font_size = 180,
    collocations = False).generate(fake_all_words)

plt.figure(figsize=(10,7))
plt.imshow(wordcloud_fake, interpolation='bilinear')
plt.axis("off")
plt.show()

# Add Labels to both df
true_df['true'] = 1
fake_df['true'] = 0

# Concat
df = pd.concat([true_df, fake_df])
display(df)

import numpy as np

titles = [text for text in df.title]

max_len = 0
titles_len = []
for title in titles:
    titles_len.append(len(title.split()))
    max_len = max(len(title.split()), max_len)

print('Number of titles:', len(titles))
print('Max length of the titles:', max_len)
print('Mean length of the titles:', np.mean(titles_len))



plt.figure(figsize=(20,5))
g = sns.countplot(x=titles_len)
g.set_xticklabels(g.get_xticklabels(), rotation=50)
plt.show()

texts = [text for text in df.text]

max_len = 0
texts_len = []
for text in texts:
    texts_len.append(len(text.split()))
    max_len = max(len(text.split()), max_len)

# g = sns.countplot(x=texts_len)
print('Mean length of the texts:', np.mean(texts_len))

from sklearn.utils import shuffle

# Purify
df = df.iloc[:,[0, -1]]

# Shuffle
df = shuffle(df).reset_index(drop=True)

display(df)

train_val_df = df.sample(frac = 0.8)
test_df = df.drop(train_val_df.index)

train_df = train_val_df.sample(frac = 0.8)
val_df = train_val_df.drop(train_df.index)

# Reset Index
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print('trainset size:', train_df.shape)
print('valset size:', val_df.shape)
print('testset size:', test_df.shape)

train_df.to_csv('train.tsv', sep='\t', index=False)
val_df.to_csv('val.tsv', sep='\t', index=False)
test_df.to_csv('test.tsv', sep='\t', index=False)

df = pd.concat([train_df, val_df, test_df])
df

import nltk
nltk.download("stopwords")

# Obtaining Additional Stopwords From nltk
from nltk.corpus import stopwords
stop_words = stopwords.words('english')
stop_words.extend(['from', 'subject', 're', 'edu', 'use'])

# Removing Stopwords And Remove Words With 2 Or Less Characters
def preprocess(text):
    result = []
    for token in gensim.utils.simple_preprocess(text):
        if token not in gensim.parsing.preprocessing.STOPWORDS and len(token) > 3 and token not in stop_words:
            result.append(token)

    return result

import gensim

# Applying The Function To The Dataframe
df['clean'] = df['title'].apply(preprocess)

list_of_words = []
for i in df.clean:
    for j in i:
        list_of_words.append(j)

total_words = len(list(set(list_of_words)))
total_words

from nltk import word_tokenize


from tensorflow.keras.preprocessing.text import one_hot, Tokenizer

# Creating A Tokenizer To Tokenize The Words And Create Sequences Of Tokenized Words
tokenizer = Tokenizer(num_words = total_words)
tokenizer.fit_on_texts(train_df['title'])
train_sequences = tokenizer.texts_to_sequences(train_df['title'])
val_sequences = tokenizer.texts_to_sequences(val_df['title'])
test_sequences = tokenizer.texts_to_sequences(test_df['title'])

from tensorflow.keras.preprocessing.sequence import pad_sequences

# Adding Padding
padded_train = pad_sequences(train_sequences,maxlen = 42, padding = 'post', truncating = 'post')
padded_val = pad_sequences(val_sequences,maxlen = 42, padding = 'post', truncating = 'post')
padded_test = pad_sequences(test_sequences,maxlen = 42, padding = 'post', truncating = 'post')

"""## RANDOM FOREST"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Initialize Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
rf_model.fit(padded_train, y_train)

# Validate the model
val_predictions = rf_model.predict(padded_val)
val_accuracy = accuracy_score(y_val, val_predictions)
print("Validation Accuracy of Random Forest Model:", val_accuracy)

"""# LSTM

# Building And Training LSTM Model
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
# Define embedding vector features
embedding_vector_features = 40
# Initialize the model
model = Sequential()
# Add the embedding layer with explicit input_length
model.add(Embedding(input_dim=total_words,
                    output_dim=embedding_vector_features,
                    input_length=42))  # Explicitly define input_length
# Add dropout to prevent overfitting
model.add(Dropout(0.3))
# Add LSTM layer
model.add(LSTM(100))
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))
model.build(input_shape=(None, 42))  # Batch size is None, sequence length is 42

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

y_train = np.asarray(train_df['true'])
y_val = np.asarray(val_df['true'])

# Training the model
model.fit(padded_train, y_train, batch_size = 64, validation_data=(padded_val, y_val), epochs = 3)
model.export('/content/drive/My Drive/lstm.keras')

"""# Assessing Trained Model Performance"""

predictions = model.predict(padded_test)

prediction_classes = (predictions > 0.5).astype("int32")

from sklearn.metrics import accuracy_score
y_test = np.asarray(test_df['true'])

accuracy = accuracy_score(y_test, prediction_classes)
print("LSTM Model Accuracy:", accuracy)


from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, prediction_classes)
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")


from sklearn.metrics import classification_report
print(classification_report(y_test, prediction_classes))

"""# Bidirectional LSTM

# Building And Training Bidirectional LSTM Model
"""

from keras.models import Sequential
from keras.layers import Embedding, Dropout, Bidirectional, LSTM, Dense, Input

# Define embedding vector features
embedding_vector_features = 40
input_length = 20  # Matches the maximum padded sequence length

# Initialize the model
model = Sequential()

# Add input layer for clear shape inference
model.add(Input(shape=(input_length,)))

# Add embedding layer
model.add(Embedding(input_dim=total_words,  # Total vocabulary size
                    output_dim=embedding_vector_features,
                    input_length=input_length))

# Add dropout layer
model.add(Dropout(0.3))

# Add bidirectional LSTM layer
model.add(Bidirectional(LSTM(100)))

model.add(Dropout(0.3))

model.add(Dense(1, activation='sigmoid'))


model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

print(model.summary())

y_train = np.asarray(train_df['true'])
y_val = np.asarray(val_df['true'])

# Training the model
model.fit(padded_train, y_train, batch_size = 64, validation_data=(padded_val, y_val), epochs = 3)
model.save('/content/drive/My Drive/bilstm.keras')

"""# Assessing Trained Model Performance"""

predictions = model.predict(padded_test)

prediction_classes = (predictions > 0.5).astype("int32")


y_test = np.asarray(test_df['true'])

accuracy = accuracy_score(y_test, prediction_classes)
print("Bidirectional LSTM Model Accuracy:", accuracy)


cm = confusion_matrix(y_test, prediction_classes)
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")


print(classification_report(y_test, prediction_classes))

"""# CNN-BiLSTM

# Building And Training CNN Model
"""

## Creating model Using CNN
from keras.layers import Conv1D, MaxPool1D

embedding_vector_features=40
model=Sequential()
model.add(Embedding(total_words,embedding_vector_features,input_length=20))

model.add(Dropout(0.3))

model.add(Conv1D(32, 5, activation='relu'))
model.add(MaxPool1D())

model.add(Conv1D(32, 5, activation='relu'))
model.add(MaxPool1D())

model.add(Bidirectional(LSTM(100)))
model.add(Dropout(0.3))

model.add(Dense(1,activation='sigmoid'))
model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'])
print(model.summary())

y_train = np.asarray(train_df['true'])
y_val = np.asarray(val_df['true'])

# Training the model
model.fit(padded_train, y_train, batch_size = 64, validation_data=(padded_val, y_val), epochs = 3)
model.save('/content/drive/My Drive/cnnbilstm.keras')

"""# Assessing Trained Model Performance"""

# Making predictions
predictions = model.predict(padded_test)

# Convert probabilities to binary class labels (0 or 1)
prediction_classes = (predictions > 0.5).astype("int32")


y_test = np.asarray(test_df['true'])
accuracy = accuracy_score(y_test, prediction_classes)
print("CNN Model Accuracy:", accuracy)


cm = confusion_matrix(y_test, prediction_classes)
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")


print(classification_report(y_test, prediction_classes))
