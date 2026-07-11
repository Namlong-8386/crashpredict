import os
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = 'ticket_prediction_model.h5'
ENCODER_PATH = 'label_encoder_rnn.joblib'
SEQUENCE_LENGTH = 20


def _build_model(input_dim, output_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=input_dim, output_dim=50, input_length=SEQUENCE_LENGTH - 1),
        tf.keras.layers.LSTM(100),
        tf.keras.layers.Dense(output_dim, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def _load_or_train(X_train, y_train, X_test, y_test, input_dim, output_dim):
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            if model.input_shape[-1] == SEQUENCE_LENGTH - 1 and model.output_shape[-1] == output_dim:
                return model
            print("Saved RNN model shape mismatch. Retraining...")
        except Exception as e:
            print(f"Failed to load saved RNN model: {e}. Retraining...")

    model = _build_model(input_dim, output_dim)
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=0)
    model.save(MODEL_PATH)
    print(f"RNN model saved to {MODEL_PATH}")
    return model


def predict_rnn():
    data = pd.read_csv('data.csv')
    target = data['ticket']

    label_encoder = LabelEncoder()
    target_encoded = label_encoder.fit_transform(target)
    joblib.dump(label_encoder, ENCODER_PATH)

    unique_classes = len(np.unique(target_encoded))
    sequences = [target_encoded[i:i + SEQUENCE_LENGTH] for i in range(len(target_encoded) - SEQUENCE_LENGTH)]
    sequences = np.array(sequences)
    X = sequences[:, :-1]
    y = sequences[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = _load_or_train(X_train, y_train, X_test, y_test, unique_classes, unique_classes)

    last_sequence = target_encoded[-SEQUENCE_LENGTH + 1:]
    predicted_class = np.argmax(model.predict(np.expand_dims(last_sequence, axis=0), verbose=0))

    predicted_ticket = label_encoder.inverse_transform([predicted_class])[0]
    return predicted_ticket / 100.0
