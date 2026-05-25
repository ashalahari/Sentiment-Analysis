import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("training.1600000.processed.noemoticon.csv",
                 encoding='latin-1',
                 header=None)

# Keep only required columns
df = df[[0, 5]]

# Rename columns
df.columns = ['sentiment', 'tweet']

# Convert sentiment labels
df['sentiment'] = df['sentiment'].replace(4, 1)

# Use small sample for fast training
df = df.sample(20000)

# Split data
X = df['tweet']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text into numbers
vectorizer = TfidfVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()

model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_test_vec)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# User input prediction
while True:
    text = input("\nEnter tweet (or type exit): ")

    if text.lower() == "exit":
        break

    text_vec = vectorizer.transform([text])

    prediction = model.predict(text_vec)

    if prediction[0] == 1:
        print("Positive Sentiment 😊")
    else:
        print("Negative Sentiment 😠")