from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from data import load_data, split
from tfidf_model import top_words, train

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def sets():
    return split(load_data())


@pytest.fixture(scope="module")
def model(sets):
    return train(sets[0])


def test_no_article_is_in_both_sets(sets):
    train_set, test_set = sets
    assert not set(train_set["text"]) & set(test_set["text"])
    assert len(train_set) + len(test_set) == 2126


def test_accuracy_on_unseen_articles(model, sets):
    assert model.score(sets[1]["text"], sets[1]["category"]) > 0.95


@pytest.mark.parametrize("text, topic", [
    ("the striker scored a late goal and the team won the match", "sport"),
    ("the bank said profits and shares rose as the economy grew", "business"),
    ("the prime minister and labour mps debated the election", "politics"),
])
def test_simple_sentences(model, text, topic):
    assert model.predict([text])[0] == topic


def test_top_words_come_from_the_text(model):
    words = top_words(model, "the striker scored a goal", "sport")
    assert words and set(words) <= {"striker", "scored", "goal"}


def test_app_handles_normal_empty_and_unknown_text():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "Sport"
    assert app.text_area[0].set_value(" ").run().info
    assert app.text_area[0].set_value("zzzz qqqq").run().warning
    assert not app.exception
