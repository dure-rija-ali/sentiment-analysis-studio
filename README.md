
# Sentiment Analysis Studio

A machine learning application that classifies text sentiment as Positive or Negative using Natural Language Processing (NLP).

## Overview

Sentiment Analysis Studio is an educational project developed using Python, Streamlit, and Scikit-learn. It demonstrates how machine learning can be used to identify sentiment in textual data.

Users can enter a sentence and receive a sentiment prediction along with the model's estimated confidence.

## Features

- Interactive text input
- Positive and Negative sentiment classification
- TF-IDF text vectorization
- Logistic Regression classifier
- Estimated prediction confidence
- Interactive Streamlit interface

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression

## How It Works

1. The user enters a sentence or text.
2. TF-IDF converts the text into numerical features.
3. Logistic Regression predicts the sentiment.
4. The application displays the predicted sentiment.
5. The model displays its estimated prediction confidence.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dure-rija-ali/sentiment-analysis-studio.git
cd sentiment-analysis-studio
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

## Project Structure

```text
sentiment-analysis-studio/
│
├── app.py
├── requirements.txt
└── README.md
```

## Limitations

This project uses a small illustrative dataset containing 12 text examples. It is intended for educational demonstration and is not suitable for reliable real-world sentiment analysis.

The displayed confidence represents the model's estimated probability and does not guarantee prediction accuracy.

## Future Improvements

- Train on a larger labelled dataset.
- Introduce neutral sentiment classification.
- Add model evaluation metrics.
- Improve text preprocessing.
- Add data visualizations.

## Author

**Rija Ali**

AI & Machine Learning Developer

[GitHub Profile](https://github.com/dure-rija-ali)
