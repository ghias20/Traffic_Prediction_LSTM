import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load Dataset
df = pd.read_csv("data/Metro_Interstate_Traffic_Volume.csv")

# Keep only target column
data = df[['traffic_volume']]

# Scale Data
scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Create Sequences
sequence_length = 24

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(
        scaled_data[i-sequence_length:i]
    )

    y.append(
        scaled_data[i]
    )

X = np.array(X)
y = np.array(y)

print("X Shape:", X.shape)
print("Y Shape:", y.shape)

# Build LSTM Model
model = Sequential()

model.add(
    LSTM(
        units=64,
        input_shape=(X.shape[1], X.shape[2])
    )
)

model.add(
    Dense(32, activation='relu')
)

model.add(
    Dense(1)
)

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train
model.fit(
    X,
    y,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)

# Save Model
model.save("traffic_lstm.keras")

print("Model Saved Successfully")