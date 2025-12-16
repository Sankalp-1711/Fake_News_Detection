# Fake News Detection 📰

This project implements a **Fake News Detection system** using **Natural Language Processing (NLP)** and **Machine Learning / Deep Learning models**. The goal is to classify news articles as **Real** or **Fake** based on their titles.

---

## 📂 Dataset

The dataset contains two files:
- `True.csv` – real news articles  
- `Fake.csv` – fake news articles  

Each article includes a title, text, subject, and date.  
Labels used:
- `1` → Real News  
- `0` → Fake News  

---

## 🧠 Models Implemented

- Random Forest  
- LSTM  
- Bidirectional LSTM  
- CNN + Bidirectional LSTM  

These models are trained and compared to evaluate performance.

---

## 🔧 Tech Stack

Python  
Pandas, NumPy  
NLTK, Gensim  
Scikit-learn  
TensorFlow / Keras  
Matplotlib, Seaborn  

---

## 🧹 Text Preprocessing

- Tokenization and lowercasing  
- Stopword removal  
- Cleaning using NLP techniques  
- Padding sequences for deep learning models  

Only the **news title** is used for classification.

---

## 📊 Evaluation

Models are evaluated using:
- Accuracy  
- Confusion Matrix  
- Precision, Recall, and F1-score  

---

## 🚀 How to Run

1. Upload and extract the dataset  
2. Install required libraries  
3. Run the notebook cells sequentially  
4. Train and evaluate the models  

---

## 📌 Conclusion

Deep learning models, especially **CNN + BiLSTM**, perform better than traditional machine learning approaches for fake news detection.


