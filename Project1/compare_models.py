import json
import os
from urllib import error, request

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")


def predict_with_local_llm(review):
    prompt = (
        "Classify this movie review as either positive or negative.\n"
        "Reply with exactly one word: positive or negative.\n\n"
        f"Review: {review}"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }

    req = request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    raw_text = body.get("response", "").strip().lower()

    if "positive" in raw_text:
        return "positive"
    if "negative" in raw_text:
        return "negative"
    return None

# ============================================================
# Step 1: Load and split the data
# ============================================================
df = pd.read_csv("data/IMDB-Dataset.csv")

X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'],
    test_size=0.2, random_state=42, stratify=df['sentiment']
)

print(f"Training: {len(X_train)} | Test: {len(X_test)}\n")

# ============================================================
# Step 2: Define different model combinations
# ============================================================
models = {
    # Original model (baseline from split_data.py)
    "1. CountVectorizer + Naive Bayes": Pipeline([
        ("vectorizer", CountVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
        ("classifier", MultinomialNB())
    ]),

    # Improvement: TF-IDF weighs words by importance instead of just counting
    "2. TF-IDF + Naive Bayes": Pipeline([
        ("vectorizer", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), max_features=50000)),
        ("classifier", MultinomialNB())
    ]),

    # Improvement: Logistic Regression is a stronger classifier than Naive Bayes
    "3. TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), max_features=50000)),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    # Improvement: SVM (Support Vector Machine) works well for text classification
    "4. TF-IDF + SVM": Pipeline([
        ("vectorizer", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), max_features=50000)),
        ("classifier", LinearSVC(max_iter=2000))
    ]),

    # Improvement: TF-IDF with trigrams captures longer phrases like "not very good"
    "5. TF-IDF (trigrams) + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 3), max_features=80000)),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),
}

# ============================================================
# Step 3: Train and evaluate each model
# ============================================================
results = []

for name, pipeline in models.items():
    print(f"Training: {name}...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results.append((name, accuracy))

    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")

# ============================================================
# Step 4: Summary comparison
# ============================================================
print("=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)

# Sort by accuracy (best first)
results.sort(key=lambda x: x[1], reverse=True)

for rank, (name, accuracy) in enumerate(results, 1):
    bar = "█" * int(accuracy * 50)  # visual bar
    print(f"  {rank}. {accuracy*100:.2f}%  {bar}  {name}")

# ============================================================
# Step 5: Detailed report for the best model
# ============================================================
best_name = results[0][0]
best_pipeline = models[best_name]
y_pred_best = best_pipeline.predict(X_test)

print(f"\nDetailed report for best model ({best_name}):")
print(classification_report(y_test, y_pred_best))

# ============================================================
# Step 6: Test best model on custom reviews
# ============================================================
print("=" * 60)
print("Custom reviews (best model):")
print("=" * 60)

custom_reviews = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film. Waste of time and money. The acting was awful.",
    "It was okay, nothing special but not bad either.",
    "The plot was confusing but the acting was brilliant.",
    "I fell asleep halfway through. So boring and predictable.",
]

for review in custom_reviews:
    prediction = best_pipeline.predict([review])[0]
    llm_prediction = predict_with_local_llm(review)
    print(f"\n  \"{review[:65]}\"")
    print(f"  Model prediction: {prediction}")
    if llm_prediction:
        print(f"  Qwen prediction:  {llm_prediction}")
    else:
        print(f"  Qwen prediction:  unavailable")

# ============================================================
# Step 7: Interactive mode - let the user type their own reviews
# ============================================================
print("\n" + "=" * 60)
print("INTERACTIVE MODE")
print("Type a movie review and the best model will predict the sentiment.")
print("Type 'quit' to exit.")
print("=" * 60)

while True:
    review = input("\nYour review: ").strip()
    if review.lower() == 'quit':
        print("Goodbye!")
        break
    if not review:
        print("Please type a review.")
        continue
    prediction = best_pipeline.predict([review])[0]
    llm_prediction = predict_with_local_llm(review)
    print(f"Model prediction: {prediction}")
    if llm_prediction:
        print(f"Qwen prediction:  {llm_prediction}")
    else:
        print("Qwen prediction:  unavailable")
