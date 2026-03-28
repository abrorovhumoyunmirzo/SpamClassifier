# Spam Message Classifier

## About this project
This project is a machine learning model that classifies SMS messages as **spam** or **ham** (not spam).  
I used **TF-IDF with n-grams** and **Multinomial Naive Bayes** to train the model.

---

## Dataset
I used the [SMS Spam Collection](https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv).  
- Total messages: 5572  
- Ham: 4825  
- Spam: 747  

---

## How the model works
1. Convert text messages into numbers using TF-IDF (words and word pairs).  
2. Train a Multinomial Naive Bayes classifier on these features.  
3. Split the data 80/20 with stratification, so spam and ham are balanced in train and test sets.

---

## Results
- Accuracy on test data: ~0.94  
- 5-fold cross-validation: ~0.94  
- The model works well, but it can make mistakes on new short messages, like `"Free money now!!!"`.  
  This shows that ML models need good coverage of real-world data.

---

## What I learned
- Text preprocessing and TF-IDF
- How classification models work
- Limitations of ML on unseen data

---

## Example
```python
from spam_classifier import model

examples = [
    "Free money now!!!",
    "WIN a free prize now",
    "Hey, are you coming?",
    "Call me later"
]

predictions = model.predict(examples)
for msg, pred in zip(examples, predictions):
    print(msg, "->", pred)