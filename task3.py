# Step 1: Import Libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Step 2: Load Dataset
dataset = pd.read_csv(r"C:\Users\Admin\Desktop\lab4\synthetic_text_data.csv")

# Step 3: Separate features and labels
X_text = dataset['text']
y = dataset['label']

# Step 4: Convert text into numeric form
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X_text)

# Step 5: Split dataset (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train the Naïve Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 7: Predict on test data
y_pred = model.predict(X_test)

# Step 8: Evaluate model accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")
