import streamlit as st
import joblib 

st.title("Movie Review Sentiment Analysis")

st.write("Enter a movie review below to predict whether the sentiment is positive or negative.")

model = joblib.load("models/sentiment_model.pkl")

review = st.text_area("Movie Review", value="The movie was amazing and the acting was excellent!")

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review to analyze.")
    else:
        prediction = model.predict([review])[0]

        probabilities = model.predict_proba([review])[0]
        classes = model.classes_

        probability_map = dict(zip(classes, probabilities))

        positive_probability = probability_map["Positive"]
        negative_probability = probability_map["Negative"]

        if prediction.lower() == "positive":
            st.success("Prediction: Positive sentiment")
        else:
            st.error("Prediction: Negative sentiment")

        st.write("Prediction Probabilities:")
        st.write(f"Positive Probability: {positive_probability:.2%}")
        st.write(f"Negative Probability: {negative_probability:.2%}")