#Import pandas to load and handle the dataset
import pandas as pd

#Import train test split to devide data into training and testing sets
from sklearn.model_selection import train_test_split

#Import TfidVectorizer to convert text into numerical features
from sklearn.feature_extraction.text import TfidfVectorizer

#Import LogisticRegression for text classification
from sklearn.linear_model import LogisticRegression

#Import Pipeline to combine vectorization and model training 
from sklearn.pipeline import Pipeline

#Import evaluation metrics
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#Import joblib to save the trained model
import joblib

#Import os to create folders if they do not exist 
import os

#Path to dataset
Data_Path = "data/movie_reviews.csv"

#Path to save model
Model_path = "models/sentiment_model.pkl"

# Load dataset
df = pd.read_csv(Data_Path)

#Show first few rows
print(df.head)

#Separate input text and target label
X = df["review"]
y = df["sentiment"]

#Split dataset into train and test sets
#Stratify=y keeps Positive/Negative ratio balanced in train and test dataset
X_train, X_test,y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)

#Create a pipeline
#Step 1: Convert review text into TF-IDF numeric features 
#Step 2: Train Logistic Regression Classifier
pipeline = Pipeline(steps=[("tfidf", TfidfVectorizer(lowercase=True, stop_words=None, max_features=1000, ngram_range=(1,2))),("model",LogisticRegression(max_iter=2000))])

#Train the model
pipeline.fit(X_train,y_train)

y_pred = pipeline.predict(X_test)

#Calculate accuracy 
accuracy = accuracy_score(y_test, y_pred)

# Print model performance
print("\nModel Performance:")
print(f"Accuracy: {accuracy:.2f}")


# Print confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Print precision, recall, and F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)


# Save pipeline
# This saves both TF-IDF vectorizer and trained model together
joblib.dump(pipeline, Model_path)


# Confirm save
print(f"\nModel saved successfully at: {Model_path}")