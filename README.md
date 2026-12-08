# Sarcasm Detection Using NLP

A text-classification project that predicts whether a news headline is
sarcastic or genuine using a custom Transformer encoder built with
TensorFlow/Keras.

## Project Overview

This notebook explores sarcasm detection in news headlines. It combines
two versions of the News Headlines Dataset for Sarcasm Detection,
performs exploratory data analysis and text preprocessing, and trains a
neural network based on the Transformer encoder block.

The target column is `is_sarcastic`:

-   `1` --- sarcastic headline
-   `0` --- genuine (non-sarcastic) headline

## Dataset

The notebook loads these JSON Lines files:

-   `Sarcasm_Headlines_Dataset_v2.json`
-   `Sarcasm_Headlines_Dataset.json`

Data Set Source:

``` text
https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection
```

Each dataset is reduced to the `headline` and `is_sarcastic` columns,
then concatenated into one DataFrame. The notebook does not include the
dataset files, so download them and place them in the expected directory
(or update the file paths in the notebook).

## Workflow

1.  **Load and combine data** from the two JSON Lines datasets.
2.  **Explore the data**, including missing values, class distribution,
    and headline lengths.
3.  **Preprocess headlines**:
    -   Convert text to lowercase.
    -   Remove non-alphanumeric characters.
    -   Remove English stop words while retaining `not`.
    -   Apply WordNet verb lemmatization.
    -   Use spaCy named-entity recognition to inspect entity types.
4.  **Inspect numeric information** in headlines. Numbers are retained
    because dates, times, and cardinal values can contribute to a
    headline's meaning.
5.  **Remove a length outlier**: rows whose cleaned headline has 107
    words are dropped.
6.  **Visualize vocabulary** with separate word clouds for sarcastic and
    genuine headlines.
7.  **Prepare model inputs** using a Keras tokenizer and padded
    sequences.
8.  **Train and evaluate** a Transformer encoder classifier.

## Model

The notebook implements two custom Keras layers:

-   `TokenAndPositionEmbedding` --- adds token embeddings and positional
    embeddings.
-   `TransformerEncoder` --- applies multi-head self-attention, a
    feed-forward network, residual connections, layer normalization, and
    dropout.

The model then uses global average pooling, dropout, and a sigmoid
output layer for binary classification.

Model configuration in the notebook:

  Parameter                                    Value
  --------------------------- ----------------------
  Maximum sequence length                         20
  Embedding dimension                             50
  Attention heads                                  2
  Feed-forward hidden units                       32
  Optimizer                                     Adam
  Learning rate                               0.0003
  Loss                          Binary cross-entropy
  Batch size                                      32
  Maximum epochs                                  25

The dataset is split into training, validation, and test sets using
stratified splits, with an intended 80:10:10 ratio and
`random_state=42`.

## Evaluation

The notebook evaluates the model using:

-   Training and validation loss curves
-   Training and validation accuracy curves
-   ROC curve and ROC-AUC score
-   Classification report
-   Confusion matrix

For the final classification report and confusion matrix, predicted
probabilities are converted to class labels using a threshold of `0.85`.

No fixed performance score is stated here because the notebook
calculates the results when it is run; actual values depend on the
execution environment and training run.

## Requirements

The notebook uses Python and the following packages:

-   NumPy
-   pandas
-   Matplotlib
-   Seaborn
-   WordCloud
-   Plotly
-   NLTK
-   spaCy
-   tqdm
-   TensorFlow (including Keras)
-   scikit-learn

Install the Python packages with:

``` bash
pip install numpy pandas matplotlib seaborn wordcloud plotly nltk spacy tqdm tensorflow scikit-learn
```

Download the spaCy English model and NLTK stop-word data:

``` bash
python -m spacy download en_core_web_sm
```

The notebook also runs:

``` python
nltk.download("stopwords")
```

The `WordNetLemmatizer` may additionally require the NLTK WordNet
corpus. If it is missing, download it in Python:

``` python
import nltk
nltk.download("wordnet")
nltk.download("omw-1.4")
```

## Running the Notebook

1.  Clone or download this project.
2.  Download the News Headlines Dataset for Sarcasm Detection and put
    both JSON files in the expected input directory, or edit the paths
    in the data-loading cell.
3.  Install the dependencies listed above.
4.  Ensure the spaCy model and required NLTK resources are installed.
5.  Open `Sarcasam Detection Using NLP.ipynb` in Jupyter Notebook,
    JupyterLab, or a compatible notebook environment.
6.  Run the cells in order.

## Notes

-   The notebook uses a Kaggle-style relative dataset path. Update it if
    your local folder structure differs.
-   The model definition sets `vocab_size = 20886` explicitly. If the
    tokenizer produces a different vocabulary size, set the model's
    `vocab_size` from the computed `vocab_size` variable to keep the
    embedding layer consistent.
-   A model checkpoint and learning-rate-reduction callback are defined
    in the notebook, but the shown `model.fit()` call passes only the
    early-stopping callback.
-   The final evaluation uses a probability threshold of `0.85`, rather
    than the default binary threshold of `0.5`. This choice affects
    precision and recall and should be considered when interpreting the
    classification report and confusion matrix.
-   The notebook is an experimental implementation; results should be
    verified by running the full workflow.

## Repository Contents

``` text

├── README.md
|── PREREQUISITES.md
└── Sarcasam Detection Using NLP.ipynb
```

## License

No license information is specified in the notebook. Add a license file
if you intend to distribute or reuse this project publicly.
<div align="center">

## Thank You : )
Vedururu Srinivasa Rao
</div>