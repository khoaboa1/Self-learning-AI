import json
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Declare a global variable to store the trained pipeline
sentiment_analysis_pipeline = None

def calcSentiment_train(trainFile):
    # Refer to the variable declared outside the function, so no local copy is made
    global sentiment_analysis_pipeline

    # An array to store all reviews read from file
    reviews = []

    # An array to store all boolean sentiment variables respectively to the reviews
    sentiments = []

    # Read training file and populate the reviews and sentiments array
    with open(trainFile, 'r') as training_file:
        for line in training_file:
            data = json.loads(line)
            reviews.append(data["review"])
            sentiments.append(data["sentiment"])

    # Creates a pipeline object
    # Pipeline has 2 steps:
    # 1. Vectorizes the text: turn text into lowercase, remove common stop words in English, split the sentence into words, and generate n-gram
    # 2. Use the produced vector and label to learn which patterns are "positive" and "negative"
    sentiment_analysis_pipeline = Pipeline([
        ("vectorizer", CountVectorizer(
            # Change every word to lower case, otherwise same word with capital letters would be treated as a different word
            lowercase=True,

            # Removes common English stop words such as the, this... etc
            # Because these words are used often in a sentence but mostly carry no meaning
            stop_words='english',

            # Use n-gram to recognize patterns
            # Here I chose to use unigram, bigram, and trigram
            # This is because not only does it capture individual words, it can also capture short phrases, which will make prediction more accurate
            ngram_range=(1, 3)
        )),
        ("classifier", MultinomialNB())
    ])

    # Use the data to train the pipeline object
    sentiment_analysis_pipeline.fit(reviews, sentiments)

def calcSentiment_test(review):
    # Refer to global variable, not local copy
    global sentiment_analysis_pipeline

    # Predict function takes in a review, performs vectorization and classfication, and returns an array containing one boolean result
    prediction = sentiment_analysis_pipeline.predict([review])

    # Return the resulting prediction
    return bool(prediction[0])
