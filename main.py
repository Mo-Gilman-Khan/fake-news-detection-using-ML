import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download('stopwords')

# Load data
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

# Label
fake["label"] = 0
true["label"] = 1

# Combine & shuffle
df = pd.concat([fake, true]).sample(frac=1).reset_index(drop=True)

# Clean text
def clean(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    return text.lower()

df["text"] = df["text"].apply(clean)

# Features
X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Demo prediction
sample = ["Breaking: government announces new policy"]
print("Sample:", model.predict(vectorizer.transform(sample)))