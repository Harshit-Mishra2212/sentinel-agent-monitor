import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler

WINDOW_SIZE = 30
FEATURES = 3
LSTM_UNITS = 64
EPOCHS = 30
BATCH_SIZE = 32
ANOMALY_THRESHOLD_PERCENTILE = 95

def generate_normal_sequence(n_steps):
    timing = np.random.normal(loc=120, scale=5, size=n_steps)
    gas = np.random.normal(loc=21000, scale=300, size=n_steps)
    api_response = np.random.normal(loc=45, scale=3, size=n_steps)
    return np.column_stack([timing, gas, api_response])

def inject_leakage(sequence, start, end):
    corrupted = sequence.copy()
    length = end - start
    corrupted[start:end, 0] += np.linspace(0, 40, length)
    corrupted[start:end, 1] -= np.linspace(0, 3000, length)
    corrupted[start:end, 2] += np.linspace(0, 25, length)
    return corrupted

def make_windows(data, window_size):
    windows = []
    for i in range(len(data) - window_size):
        windows.append(data[i:i + window_size])
    return np.array(windows)

def build_model(window_size, n_features):
    inputs = keras.Input(shape=(window_size, n_features))

    x = keras.layers.Bidirectional(
        keras.layers.LSTM(LSTM_UNITS, return_sequences=True)
    )(inputs)

    attention_scores = keras.layers.Dense(1, activation='tanh')(x)
    attention_weights = keras.layers.Softmax(axis=1)(attention_scores)
    context = keras.layers.Multiply()([x, attention_weights])
    context = keras.layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(context)

    x = keras.layers.RepeatVector(window_size)(context)

    x = keras.layers.Bidirectional(
        keras.layers.LSTM(LSTM_UNITS, return_sequences=True)
    )(x)

    outputs = keras.layers.TimeDistributed(
        keras.layers.Dense(n_features)
    )(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

def compute_anomaly_score(model, window):
    window_input = window[np.newaxis, :, :]
    reconstruction = model.predict(window_input, verbose=0)
    score = np.mean(np.abs(window - reconstruction[0]))
    return score

def main():
    print("Generating normal agent behavioral data for training...")
    normal_data = generate_normal_sequence(2000)

    scaler = MinMaxScaler()
    normal_scaled = scaler.fit_transform(normal_data)

    train_windows = make_windows(normal_scaled, WINDOW_SIZE)

    print(f"Training on {len(train_windows)} normal windows...")
    model = build_model(WINDOW_SIZE, FEATURES)
    model.fit(
        train_windows, train_windows,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=0
    )
    print("Training complete.")

    print("Computing anomaly threshold from normal data...")
    train_scores = [
        compute_anomaly_score(model, w) for w in train_windows[:200]
    ]
    threshold = np.percentile(train_scores, ANOMALY_THRESHOLD_PERCENTILE)
    print(f"Threshold set at {threshold:.6f} ({ANOMALY_THRESHOLD_PERCENTILE}th percentile of normal scores)")

    print("\nStarting real-time monitoring of live agent stream...")
    print(f"{'Step':<8} {'Timing(ms)':<14} {'Gas':<10} {'API(ms)':<10} {'Score':<12} {'Status'}")
    print("-" * 70)

    live_sequence = generate_normal_sequence(300)
    live_sequence = inject_leakage(live_sequence, start=150, end=250)
    live_scaled = scaler.transform(live_sequence)

    for i in range(WINDOW_SIZE, len(live_scaled)):
        window = live_scaled[i - WINDOW_SIZE:i]
        score = compute_anomaly_score(model, window)
        status = "ANOMALY DETECTED" if score > threshold else "normal"
        raw = live_sequence[i]
        print(f"{i:<8} {raw[0]:<14.1f} {raw[1]:<10.0f} {raw[2]:<10.1f} {score:<12.6f} {status}")

if __name__ == "__main__":
    main()
