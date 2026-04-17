# IMDB Sentiment Analysis

Comparing different machine learning approaches for classifying movie reviews as **positive** or **negative** using the [IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (50,000 reviews).

## Dataset

- **50,000** movie reviews (25,000 positive, 25,000 negative)
- Split: **80% training** (40,000) / **20% testing** (10,000)
- Stratified split to preserve the positive/negative balance in both sets

## Models

### 1. CountVectorizer + Naive Bayes (Baseline)
Counts how many times each word appears in a review, then uses Naive Bayes to classify based on word frequencies. Simple and fast, but treats all words as equally important.

### 2. TF-IDF + Naive Bayes
Replaces raw word counts with TF-IDF (Term Frequency-Inverse Document Frequency), which gives higher weight to words that are meaningful in a specific review but rare across all reviews. For example, "brilliant" gets more weight than "movie" since "movie" appears everywhere.

### 3. TF-IDF + Logistic Regression
Uses TF-IDF for word weighting but swaps Naive Bayes for Logistic Regression, a stronger classifier that can learn more complex relationships between words and sentiment.

### 4. TF-IDF + SVM (Support Vector Machine)
Uses TF-IDF with a Linear SVM classifier. SVM finds the optimal boundary between positive and negative reviews and is known to perform well on high-dimensional text data.

### 5. TF-IDF (Trigrams) + Logistic Regression
Extends Model 3 by capturing up to 3-word phrases (trigrams). This helps the model understand phrases like "not very good" or "waste of time" that carry different meaning than their individual words.

## Files

| File | Description |
|------|-------------|
| `split_data.py` | Loads the dataset, splits 80/20, trains and evaluates the baseline model |
| `compare_models.py` | Trains all 5 models and ranks them by accuracy |
| `SegmentalReview.py` | Original sentiment analysis pipeline (JSON input) |

## How to Run

```bash
# Activate virtual environment
source venv/bin/activate

# Run baseline model
python Project1/split_data.py

# Compare all 5 models
python Project1/compare_models.py
```

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd <repo-name>

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
# Get IMDB-Dataset.csv from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
# Place it in: Project1/data/IMDB-Dataset.csv
```

## Requirements

- Python 3.x
- pandas
- scikit-learn
