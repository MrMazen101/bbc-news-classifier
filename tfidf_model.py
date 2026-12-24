"""TF-IDF and logistic regression: python tfidf_model.py"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

from data import load_data, split


def train(articles):
    model = make_pipeline(
        TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(articles["text"], articles["category"])


def top_words(model, text, topic, count=8):
    """The words in the text that pushed the model most towards the topic."""
    vectorizer, classifier = model[0], model[-1]
    row = vectorizer.transform([text]).toarray()[0]
    weights = row * classifier.coef_[list(classifier.classes_).index(topic)]
    names = vectorizer.get_feature_names_out()
    return [names[i] for i in weights.argsort()[::-1][:count] if weights[i] > 0]


if __name__ == "__main__":
    train_set, test_set = split(load_data())
    model = train(train_set)
    print(classification_report(test_set["category"], model.predict(test_set["text"]), digits=3))
