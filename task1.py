# Step 1: Import Libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Step 2: Load your dataset
dataset = pd.read_csv(r"C:\Users\Admin\Desktop\lab4\synthetic_text_data.csv")

# Step 3: Display first few rows
print(dataset.head())

# Step 4: Check column names
print("\nColumns in dataset:", dataset.columns)

# Step 5: Separate features (X) and labels (y)
X_text = dataset['text']
y = dataset['label']

# Step 6: Convert text into numeric form using CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X_text)

# Step 7: Show results
print("\n🧩 Vocabulary / Feature Names (first 10):")
print(vectorizer.get_feature_names_out()[:10])  # only first 10 words shown

print("\n📏 Shape of Transformed Data:")
print(X.shape)




