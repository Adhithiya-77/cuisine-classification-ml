# 🍽️ Cuisine Classification using Machine Learning

## 📌 Overview

This project builds a machine learning model to classify restaurant cuisines using textual features such as restaurant name and city. It applies Natural Language Processing (TF-IDF) and classification algorithms to predict the primary cuisine.

---

## 🚀 Features

* Text preprocessing and cleaning
* TF-IDF vectorization with n-grams
* Multiple models (Logistic Regression, Random Forest)
* Model evaluation using accuracy, precision, recall, and F1-score
* Handling class imbalance using top cuisines filtering

---

## 🧠 Tech Stack

* Python
* Pandas
* Scikit-learn
* NumPy

---

## 📊 Model Performance

* Accuracy: **~60–62%**
* Performs well on frequent cuisines (Pizza, North Indian, Bakery)
* Lower performance on rare cuisines due to class imbalance

---

## 📂 Project Structure

```
cuisine-classification/
│── data/
│   └── Dataset.csv
│── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│── main.py
│── requirements.txt
│── README.md
```

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## 💡 Future Improvements

* Streamlit UI for live cuisine prediction
* Confusion matrix visualization
* Hyperparameter tuning

---

## 👤 Author

**Adhithiya V**
