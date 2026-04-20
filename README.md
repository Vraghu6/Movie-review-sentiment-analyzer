# Movie Review Sentiment Analyzer

This project predicts whether a movie review has positive or negative sentiment using a supervised NLP classification model.

## Project Overview

The goal of this project is to learn the basic Natural Language Processing workflow:

- Load text data
- Convert text into numerical features using TF-IDF
- Train a classification model
- Evaluate model performance
- Save the trained model pipeline
- Build a Streamlit app for sentiment prediction

## Tech Stack

- Python
- Pandas
- scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit
- Joblib

## Features

The app allows users to enter a movie review and returns:

- Predicted sentiment
- Positive probability
- Negative probability

## How to Run

### 1. Create virtual environment

````bash
python3 -m venv venv
source venv/bin/activate

### 2. Install Dependencies
pip install -r requirements.txt

###3.python src/train_model.py
python src/train_model.py

###4 Run the app
streamlit run app.py

Model

The project uses a scikit-learn Pipeline with:

TF-IDF Vectorizer
Logistic Regression classifier
Evaluation Metrics

The model is evaluated using:

Accuracy
Confusion Matrix
Precision
Recall
F1-score
Limitations

This project uses a small educational dataset. The model is intended to demonstrate the NLP classification workflow, not production-level sentiment analysis.

Future Improvements
Use a larger IMDb movie review dataset
Add text cleaning and lemmatization
Compare Logistic Regression, Naive Bayes, and SVM
Add neutral sentiment class
Deploy the app online


---

# Step 11: Push to GitHub

Create a GitHub repo:

```text
movie-review-sentiment-analyzer
````
