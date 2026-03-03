
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# Step 1: Load the pantun dataset
df = pd.read_excel("pantun_data.xlsx")  
print("Sample Data:")
print(df.head())

# Step 2: Prepare data
X = df["pantun"]
y = df["emotion"]

# Step 3: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Build NLP pipeline with TF-IDF and Logistic Regression
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression(max_iter=1000))
])

# Step 5: Train the model
model.fit(X_train, y_train)
print("Training completed.")

# Step 6: Evaluate the model
y_pred = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 7: Save the trained model to a file
joblib.dump(model, "pantun_emotion_model.pkl")
print("\nModel saved to 'pantun_emotion_model.pkl'")
