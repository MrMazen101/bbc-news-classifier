import pandas as pd
import streamlit as st

from data import load_data, split
from tfidf_model import top_words, train

EXAMPLE = ("The striker scored twice in the second half as the club won the cup final, "
           "and the coach praised the players after the match.")

st.set_page_config(page_title="BBC News Classifier", page_icon="📰")


@st.cache_resource
def get_model():
    return train(split(load_data())[0])


model = get_model()
st.title("BBC News Classifier")
text = st.text_area("Paste a news article in English", EXAMPLE, height=200)

if not text.strip():
    st.info("Paste some text to see its topic.")
else:
    chances = pd.Series(model.predict_proba([text])[0], index=model.classes_)
    topic = chances.idxmax()
    words = top_words(model, text, topic)
    if not words:
        st.warning("None of these words were in the training articles, so there is no useful prediction.")
    else:
        st.metric("Topic", topic.capitalize())
        st.write(f"Confidence: {chances.max():.0%}")
        st.bar_chart(chances, horizontal=True)
        st.write("**Words that decided it:** " + ", ".join(words))
