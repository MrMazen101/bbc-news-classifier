from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "data" / "bbc-text.csv"


def load_data(path=DATA_PATH):
    """The raw file repeats 99 articles. Copies in both training and test data would inflate the score."""
    return pd.read_csv(path).drop_duplicates("text").reset_index(drop=True)


def split(articles, seed=42):
    """80% train, 20% test, with the same mix of topics in both."""
    return train_test_split(articles, test_size=0.2, random_state=seed, stratify=articles["category"])
