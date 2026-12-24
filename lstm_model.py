"""Recurrent networks on the same split: python lstm_model.py (needs requirements-lstm.txt)"""
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers

from data import load_data, split

VOCABULARY = 5000
LENGTH = 200     # Words read from each article
EMBEDDING = 64


def build_model(vectorizer, recurrent_layer, classes):
    return tf.keras.Sequential([
        tf.keras.Input(shape=(1,), dtype=tf.string),
        vectorizer,
        # mask_zero makes the network skip the padding after short articles
        layers.Embedding(VOCABULARY, EMBEDDING, mask_zero=True),
        layers.Dropout(0.5),
        recurrent_layer,
        layers.Dense(classes, activation="softmax"),
    ])


def as_input(texts):
    return tf.constant(np.asarray(texts, dtype=object).reshape(-1, 1), dtype=tf.string)


def train_and_test(make_layer, epochs=20):
    train_set, test_set = split(load_data())
    topics = sorted(train_set["category"].unique())
    # Early stopping needs its own validation data, so the test set stays unseen
    fit_set, valid_set = train_test_split(train_set, test_size=0.15, random_state=42, stratify=train_set["category"])

    vectorizer = layers.TextVectorization(max_tokens=VOCABULARY, output_sequence_length=LENGTH)
    vectorizer.adapt(fit_set["text"].tolist())
    model = build_model(vectorizer, make_layer(), len(topics))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    def labels(rows):
        return np.array([topics.index(c) for c in rows["category"]])

    model.fit(as_input(fit_set["text"]), labels(fit_set), epochs=epochs, verbose=0,
              validation_data=(as_input(valid_set["text"]), labels(valid_set)),
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
    return model.evaluate(as_input(test_set["text"]), labels(test_set), verbose=0)[1]


if __name__ == "__main__":
    networks = {
        "Simple RNN": lambda: layers.SimpleRNN(EMBEDDING),
        "Bidirectional LSTM": lambda: layers.Bidirectional(layers.LSTM(EMBEDDING)),
    }
    for name, make_layer in networks.items():
        scores = []
        for seed in range(3):
            tf.keras.utils.set_random_seed(seed)
            scores.append(train_and_test(make_layer))
        print(f"{name}: {np.mean(scores):.1%} test accuracy (3 runs: {', '.join(f'{s:.1%}' for s in scores)})", flush=True)
