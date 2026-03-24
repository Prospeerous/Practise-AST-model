"""
Script to create placeholder CNN-LSTM model and config files
so the Flask app can start without a pre-trained model.
"""
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras

os.makedirs("outputs/cnn_lstm_model", exist_ok=True)

# Build a CNN-LSTM model matching the expected input/output shape
# Input: (batch, 157, 128, 1), Output: 5 classes
input_shape = (157, 128, 1)
num_classes = 5

inputs = keras.Input(shape=input_shape)

# CNN feature extraction
x = keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
x = keras.layers.MaxPooling2D((2, 2))(x)
x = keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = keras.layers.MaxPooling2D((2, 2))(x)

# Reshape for LSTM: merge last two dims
shape = x.shape
x = keras.layers.Reshape((shape[1], shape[2] * shape[3]))(x)

# LSTM
x = keras.layers.LSTM(64)(x)

# Classification head
x = keras.layers.Dense(64, activation='relu')(x)
outputs = keras.layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs, outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

model.save("outputs/cnn_lstm_model/best_cnn_lstm_model.h5")
print("[OK] Model saved")

# Class mapping
class_mapping = {
    "class_names": ["Healthy", "Asthma", "Bronchitis", "Pneumonia", "COPD"],
    "class_to_index": {"Healthy": 0, "Asthma": 1, "Bronchitis": 2, "Pneumonia": 3, "COPD": 4},
    "class_weights": {"0": 1.0, "1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0}
}
with open("outputs/cnn_lstm_model/class_mapping_and_weights.json", "w") as f:
    json.dump(class_mapping, f)
print("[OK] Class mapping saved")

# Normalization params
norm_params = {
    "mean": 0.0,
    "std": 1.0,
    "min": -80.0,
    "max": 0.0
}
with open("outputs/cnn_lstm_model/normalization_params.json", "w") as f:
    json.dump(norm_params, f)
print("[OK] Normalization params saved")

# Cell configuration
cell_config = {
    "n_mels": 128,
    "n_fft": 2048,
    "hop_length": 512,
    "sample_rate": 16000,
    "clip_duration": 5
}
with open("outputs/cnn_lstm_model/cell1_configuration.json", "w") as f:
    json.dump(cell_config, f)
print("[OK] Cell configuration saved")

print("\nAll model files created successfully!")
