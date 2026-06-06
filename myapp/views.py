import pandas as pd
from django.shortcuts import render
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("large_sentiment_dataset.csv")

X = data["text"]
y = data["sentiment"]

vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vectorized, y)

positive_words = {
    "good", "nice", "great", "excellent", "amazing",
    "fantastic", "awesome", "wonderful", "outstanding",
    "superb", "perfect", "brilliant", "love", "happy",
    "satisfied", "pleasant", "helpful", "reliable",
    "impressive", "recommend"
}

negative_words = {
    "bad", "poor", "terrible", "awful", "horrible",
    "worst", "hate", "disappointing", "useless",
    "annoying", "frustrating", "unhappy", "pathetic",
    "faulty", "broken", "slow", "rude",
    "expensive", "damaged", "unsatisfied"
}

def home(request):

    result = ""

    if request.method == "POST":

        text = request.POST.get("text", "")
        text = text.lower().strip()

        # Direct word matching
        if text in positive_words:
            result = "😊 Positive"

        elif text in negative_words:
            result = "😔 Negative"

        else:
            # ML prediction
            text_vector = vectorizer.transform([text])
            prediction = model.predict(text_vector)[0]

            if prediction == "Positive":
                result = "Positive"

            elif prediction == "Negative":
                result = "Negative"

            else:
                result = "Neutral"

    return render(request, "index.html", {"result": result})