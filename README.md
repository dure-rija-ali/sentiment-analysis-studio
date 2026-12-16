# Sentiment Analysis Studio

A machine learning application that classifies text as Positive or Negative using Natural Language Processing (NLP).

## Overview
An educational project built with Python, Streamlit and Scikit-learn to demonstrate text classification.

## Features
- Interactive text input
- Positive and Negative sentiment classification
- TF-IDF text vectorization
- Logistic Regression classifier
- Estimated confidence display
- Streamlit interface

## Technologies Used
- Python
- Streamlit
- Scikit-learn
- TF-IDF
- Logistic Regression

## How It Works
1. User enters text.
2. TF-IDF converts text into numerical features.
3. Logistic Regression predicts sentiment.
4. The application displays the prediction and estimated confidence.

## Installation
Clone the repository and enter its folder:

    git clone https://github.com/dure-rija-ali/sentiment-analysis-studio.git
    cd sentiment-analysis-studio

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

## Project Structure
- app.py
- README.md
- requirements.txt

## Limitations
This project uses a tiny illustrative dataset. It is intended for educational demonstration, not reliable real-world sentiment analysis.

## Future Improvements
- Use a larger labelled dataset.
- Support neutral sentiment.
- Add model evaluation metrics.
- Add data visualizations.

## Author
Rija Ali  
AI & Machine Learning Developer
