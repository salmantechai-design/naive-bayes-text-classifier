# Step 1: Import Libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Load Dataset (same as Task 1)
dataset = pd.read_csv(r"C:\Users\Admin\Desktop\lab4\synthetic_text_data.csv")

# Step 3: Separate features and labels
X_text = dataset['text']
y = dataset['label']

# Step 4: Convert text into numeric vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X_text)

# Step 5: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train a Naïve Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 7: Test model accuracy
y_pred = model.predict(X_test)
print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

# Step 8: Try on new sentences
new_texts = [
    "I love this product, it is amazing!",
    "This is the worst experience ever.",
    "I am happy with the service.",
    "The movie was boring and too long."
]

# Convert new text into same numeric format
new_X = vectorizer.transform(new_texts)

# Predict sentiment
predictions = model.predict(new_X)

print("\n🔮 Predictions on New Sentences:")
for text, label in zip(new_texts, predictions):
    print(f"{text} → {label}")
