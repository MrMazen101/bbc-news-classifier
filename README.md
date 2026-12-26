# BBC News Classifier

![tests](https://github.com/MrMazen101/bbc-news-classifier/actions/workflows/tests.yml/badge.svg)

Sorts BBC articles into business, entertainment, politics, sport or tech, and compares a simple model with
recurrent neural networks on the same data.

![Classifying a sport, a business and a technology article](docs/demo.gif)

## Results

Accuracy on 426 articles the models never saw:

| Model | Accuracy |
|---|---|
| **TF-IDF and logistic regression** | **97.2%** |
| Bidirectional LSTM (average of 3 runs) | 93.2% |
| Simple RNN (average of 3 runs) | 32.3% |

**The simple model wins.** A topic shows up in single words such as "striker" or "shares", and about 1,700
training articles are few for a neural network. The simple RNN does little better than guessing: it tends
to lose track over 200 words, which is the problem the LSTM was designed to solve.

The app uses the TF-IDF model, which also shows the words behind each decision.

## Run it

```bash
pip install -r requirements.txt
python tfidf_model.py   # train and print the scores
streamlit run app.py    # try your own text
```

To train the neural networks, which takes several minutes on a CPU:

```bash
pip install -r requirements-lstm.txt
python lstm_model.py
```

Tests: `pip install pytest`, then `python -m pytest`. They cover the data, the TF-IDF model and the app,
but not the neural networks.

## How it works

- **Repeated articles are removed.** The raw file has 2,225 rows but only 2,126 different articles. A copy
  in both training and test data would make the score look better than it is.
- **The test set is used once.** The networks stop training based on a separate validation set.

## Limits

The articles are from 2004 and 2005, so newer names and topics are unknown to the model.

## Credits

Grew out of the RNN and LSTM session in my [DEPI coursework](https://github.com/MrMazen101/DEPI_ML). Data: the
BBC News dataset by D. Greene and P. Cunningham (ICML 2006). The articles belong to the BBC and are
shared for non-commercial research.
