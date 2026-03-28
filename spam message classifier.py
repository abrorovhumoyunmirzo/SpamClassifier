import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import re

url = 'https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv'
data = pd.read_csv(url, sep='\t', header=None)

data.columns = ['label', 'message']

data = data[data['label'].isin(['ham', 'spam'])]

x = data['message'].astype(str)
y = data['label']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


model = Pipeline([
    ('vectorizer', TfidfVectorizer(ngram_range=(1,2))),
    ('clf', MultinomialNB())
])

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print('Accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

examples = [
    'Congratulations! you won a free ticket',
    'URGENT! claim your prize now',
    'Hey, are we meeting today?',
    'Call me when you arrive'
    ]

predictions = model.predict(examples)

for msg, pred in zip(examples, predictions):
    print(msg,'->', pred)

cv_scores = cross_val_score(model, x, y, cv=5, scoring='accuracy')
print('5-fold CV scores:', cv_scores)
print('Mean CV accuracy:', cv_scores.mean())
