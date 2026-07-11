import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow GPU-related messages

import joblib
import pandas as pd
import numpy as np
import hash_multiplier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

MODEL_PATH = 'duelbit_crash.h5'
SCALER_PATH = 'duelbit_crash_scaler.joblib'


def _build_model(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model


def _load_or_train(features, target):
    model = None
    scaler = None

    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        try:
            model = keras.models.load_model(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            if model.input_shape[-1] == features.shape[1]:
                return model, scaler
            print("Saved model input shape mismatch. Retraining...")
        except Exception as e:
            print(f"Failed to load saved model/scaler: {e}. Retraining...")
        model = None
        scaler = None

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = _build_model(features.shape[1])
    model.fit(X_train_scaled, y_train, epochs=50, batch_size=64, validation_split=0.2, verbose=0)
    test_loss = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Test Loss: {test_loss}")
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Model and scaler saved to {MODEL_PATH} / {SCALER_PATH}")
    return model, scaler


def predict_next_event():
    if 'hash_result' not in pd.read_csv('data.csv').columns:
        hash_multiplier.main()
    df = pd.read_csv('data.csv')
    feature_cols = ['endTime', 'ticket', 'startedAt', 'numberOfBets', 'payout', 'hash_result']
    features = df[feature_cols]
    # Train on the residual between actual ticket and provably-fair hash_result
    target = df['ticket'] - df['hash_result']

    model, scaler = _load_or_train(features, target)
    features_scaled = scaler.transform(features)

    input_data = features_scaled[:1]
    predicted_difference = model.predict(input_data, verbose=0)[0][0]
    predicted_ticket = df['hash_result'].iloc[0] + predicted_difference

    return predicted_ticket / 100
