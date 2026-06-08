from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import numpy as np

X = np.random.rand(200, 10, 1)

y = np.random.rand(200, 1)

model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(10,1)
    )
)

model.add(
    Dense(64, activation='relu')
)

model.add(
    Dense(1)
)

model.compile(
    loss='mse',
    optimizer='adam'
)

print("Training AI Music Model...\n")

model.fit(
    X,
    y,
    epochs=10,
    batch_size=16
)

print("\nGenerating Music Prediction...\n")

prediction = model.predict(X[:1])

print("Generated Music Value:")
print(prediction)