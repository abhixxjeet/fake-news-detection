import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

print("🚀 Starting Fake News Model Training...")

# Load datasets
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

print("✅ Data loaded")

# Add labels
fake["label"] = 0   # Fake
real["label"] = 1   # Real

# Combine datasets
data = pd.concat([fake, real])

# Keep only needed columns
data = data[['text', 'label']]

print("🧹 Cleaning text...")

# Clean text function (NO NLTK)
def clean_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)

data['text'] = data['text'].apply(clean_text)

# Features & labels
X = data['text']
y = data['label']

print("📊 Vectorizing...")

# Convert text → numbers
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

print("🔀 Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("🤖 Training model...")

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("📈 Evaluating...")

# Prediction
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("✅ Accuracy:", accuracy)

print("💾 Saving model...")

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("🎉 DONE! Model saved successfully.")