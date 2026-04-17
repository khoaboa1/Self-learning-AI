import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# Step 1: Load the dataset
# ============================================================
df = pd.read_csv("data/IMDB-Dataset.csv")

print(f"Total dataset size: {len(df)}")
print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}\n")

# ============================================================
# Step 2: Split 80% train, 20% test
# ============================================================
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['sentiment'])

print(f"Training set size: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
print(f"Test set size:     {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)\n")

# Separate features (X) and labels (y)
X_train = train_df['review']   # the text we feed into the model
y_train = train_df['sentiment'] # the correct answers for training
X_test = test_df['review']      # text the model has never seen
y_test = test_df['sentiment']   # correct answers to check against

# ============================================================
# Step 3: Build and train the model
# ============================================================
# Pipeline does two things in order:
#   1. CountVectorizer: turns text into numbers (word counts)
#   2. MultinomialNB: learns which word patterns are "positive" vs "negative"
pipeline = Pipeline([
    ("vectorizer", CountVectorizer(
        lowercase=True,        # "Good" and "good" are treated the same
        stop_words='english',  # remove common words like "the", "is", "a"
        ngram_range=(1, 2)     # capture single words AND two-word phrases
    )),
    ("classifier", MultinomialNB())
])

print("Training the model...")
pipeline.fit(X_train, y_train)
print("Training complete!\n")

# ============================================================
# Step 4: Test the model on unseen data
# ============================================================
y_pred = pipeline.predict(X_test)

# accuracy_score compares predictions vs actual answers
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")

# classification_report shows precision, recall, f1-score per class
print("Detailed Report:")
print(classification_report(y_test, y_pred))

# ============================================================
# Step 5: Try it on custom reviews
# ============================================================
print("=" * 50)
print("Testing on custom reviews:")
print("=" * 50)

custom_reviews = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film. Waste of time and money. The acting was awful.",
    "It was okay, nothing special but not bad either.",
]

for review in custom_reviews:
    prediction = pipeline.predict([review])[0]
    print(f"\nReview: \"{review[:60]}...\"")
    print(f"Prediction: {prediction}")
