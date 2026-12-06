# IMDB

import keras_tuner as kt
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Embedding,
    Input,
    SimpleRNN,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences

## Data

# 1. Load IMDB dataset
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=10000)

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))
review_lengths = [len(review) for review in x_train]

word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}


def decode_review(encoded_review):
    # Encoded ID = word_index ID + 3
    return " ".join(reverse_word_index.get(i - 3, "?") for i in encoded_review if i != 0)


# word_index

# Eg review
i = 6719

print("Encoded review:", x_train[i])
print("Decoded review:", decode_review(x_train[i]))
print("Sentiment:", y_train[i])

# 2. Apply Padding
max_length = 200

x_train = pad_sequences(x_train, maxlen=max_length)
x_test = pad_sequences(x_test, maxlen=max_length)

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)

plt.hist(review_lengths, bins=50, edgecolor='black')
plt.title('Distribution of Review Lengths')
plt.xlabel('Number of Words')
plt.ylabel('Frequency')

labels, counts = np.unique(y_train, return_counts=True)

plt.bar(['Negative', 'Positive'], counts)
plt.xlabel('Sentiment')
plt.ylabel('No. of Reviews')

## Model & Hyperparameter Tuning with KerasTuner


def build_model(hp):
    """Build a multi-layer SimpleRNN + Dense model for KerasTuner."""
    model = Sequential()
    model.add(Input(shape=(max_length,)))

    embedding_dim = hp.Choice("embedding_dim", [32, 64, 128])
    model.add(Embedding(input_dim=10000, output_dim=embedding_dim))

    num_rnn_layers = hp.Int("num_rnn_layers", min_value=1, max_value=3)

    for i in range(num_rnn_layers):
        units = hp.Int(f"rnn_units_{i}", min_value=32, max_value=128, step=32)
        return_sequences = i < num_rnn_layers - 1
        model.add(SimpleRNN(units, return_sequences=return_sequences))
        dropout_rate = hp.Float(f"rnn_dropout_{i}", min_value=0.1, max_value=0.5, step=0.1)
        model.add(Dropout(dropout_rate))

    num_dense_layers = hp.Int("num_dense_layers", min_value=0, max_value=2)
    for j in range(num_dense_layers):
        dense_units = hp.Int(f"dense_units_{j}", min_value=16, max_value=64, step=16)
        model.add(Dense(dense_units, activation="relu"))
        dense_dropout = hp.Float(f"dense_dropout_{j}", min_value=0.1, max_value=0.5, step=0.1)
        model.add(Dropout(dense_dropout))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


tuner = kt.RandomSearch(
    build_model,
    objective="val_accuracy",
    max_trials=8,
    executions_per_trial=1,
    directory="kt_dir",
    project_name="imdb_simplernn",
    overwrite=True,
)

early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=2,
    restore_best_weights=True,
)

tuner.search(
    x_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1,
)

print("\n=== Top 5 Trials ===")
tuner.results_summary(num_trials=5)

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print("\n=== Best Hyperparameters ===")
for k, v in best_hps.values.items():
    print(f"  {k}: {v}")

## Training Best Model

model = tuner.hypermodel.build(best_hps)
model.summary()

history = model.fit(
    x_train,
    y_train,
    epochs=6,
    batch_size=128,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1,
)

sns.lineplot(data=history.history)
plt.xlabel('Epoch')

## Testing

y_prob = model.predict(x_test)
y_pred = y_prob >= 0.5

print(classification_report(y_test, y_pred))

word_index = imdb.get_word_index()

# Reverse the word index
reverse_word_index = {value: key for key, value in word_index.items()}


def decode_review(encoded_review):
    return " ".join(reverse_word_index.get(i - 3, "?") for i in encoded_review if i != 0)


# Predict
predictions = model.predict(x_test[:5], verbose=0)

for i in range(5):
    sentiment = "Positive" if predictions[i][0] >= 0.5 else "Negative"

    print(f"\nReview {i+1}:")
    print(decode_review(x_test[i]))
    print(f"Predicted Sentiment: {sentiment}")
    print("-" * 70)
