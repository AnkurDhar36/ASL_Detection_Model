import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt

# --- 1. Load and Preprocess the Data ---

# Load the datasets
train_df = pd.read_csv('sign_mnist_train.csv')
test_df = pd.read_csv('sign_mnist_test.csv')

# Separate labels from image data
y_train = train_df['label']
X_train = train_df.drop(['label'], axis=1)

y_test = test_df['label']
X_test = test_df.drop(['label'], axis=1)

# Normalize pixel values to be between 0 and 1
X_train = X_train.values.astype('float32') / 255.0
X_test = X_test.values.astype('float32') / 255.0

# Reshape the data to 28x28x1 images (grayscale)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# One-hot encode the labels (e.g., label '3' becomes [0,0,0,1,0,...])
label_binarizer = LabelBinarizer()
y_train = label_binarizer.fit_transform(y_train)
y_test = label_binarizer.transform(y_test)

print("Data shapes:")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# --- 2. Build the Convolutional Neural Network (CNN) Model ---

model = Sequential()

# First Convolutional Block
model.add(Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Second Convolutional Block
model.add(Conv2D(128, (3, 3), padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25)) # Dropout for regularization to prevent overfitting

# Flatten the feature maps to feed into a dense layer
model.add(Flatten())

# Dense (fully connected) layers
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(24, activation='softmax')) # 24 classes for A-Y

# --- 3. Compile the Model ---

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy', # Use for multi-class classification
    metrics=['accuracy']
)

# Print a summary of the model's architecture
model.summary()

# --- 4. Train the Model ---

print("\nStarting model training...")
history = model.fit(
    X_train,
    y_train,
    epochs=10, # Number of times to iterate over the entire dataset
    batch_size=128,
    validation_data=(X_test, y_test)
)
print("Model training finished.")

# --- 5. Evaluate the Model ---

print("\nEvaluating model performance...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# --- 6. Plot Training History ---

plt.figure(figsize=(12, 5))

# Plot training & validation accuracy values
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')

plt.tight_layout()
plt.show()