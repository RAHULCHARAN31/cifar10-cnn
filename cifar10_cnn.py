"""
CNN Image Classification on CIFAR-10
Author: Rahul Charan Erigirala
Description: Convolutional Neural Network to classify 10 image categories
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("CNN IMAGE CLASSIFICATION - CIFAR-10")
print("=" * 50)
print(f"TensorFlow version: {tf.__version__}")

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────
print("\n[1] Loading CIFAR-10 dataset...")
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

CLASS_NAMES = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")
print(f"Image shape      : {X_train.shape[1:]}")
print(f"Classes          : {CLASS_NAMES}")

# Normalize pixel values to [0, 1]
X_train = X_train.astype('float32') / 255.0
X_test  = X_test.astype('float32') / 255.0

# One-hot encode labels
y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
y_test_cat  = tf.keras.utils.to_categorical(y_test, 10)

# ─────────────────────────────────────────────
# 2. VISUALIZE SAMPLE IMAGES
# ─────────────────────────────────────────────
print("\n[2] Sample images from dataset...")
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i])
    ax.set_title(CLASS_NAMES[y_train[i][0]], fontsize=10)
    ax.axis('off')
plt.suptitle('CIFAR-10 Sample Images', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('sample_images.png', dpi=120)
plt.show()
print("[Sample images saved as sample_images.png]")

# ─────────────────────────────────────────────
# 3. DATA AUGMENTATION
# ─────────────────────────────────────────────
print("\n[3] Setting up Data Augmentation...")
datagen = ImageDataGenerator(
    horizontal_flip=True,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)
datagen.fit(X_train)
print("Augmentation: horizontal flip, rotation, shift, zoom")

# ─────────────────────────────────────────────
# 4. BUILD CNN MODEL
# ─────────────────────────────────────────────
print("\n[4] Building CNN Architecture...")

model = models.Sequential([
    # Block 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Classifier
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────
# 5. TRAIN MODEL
# ─────────────────────────────────────────────
print("\n[5] Training CNN Model...")

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    datagen.flow(X_train, y_train_cat, batch_size=64),
    epochs=20,
    validation_data=(X_test, y_test_cat),
    callbacks=[early_stop],
    verbose=1
)

# ─────────────────────────────────────────────
# 6. EVALUATE MODEL
# ─────────────────────────────────────────────
print("\n[6] Evaluating Model...")
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n✅ Test Accuracy : {test_acc * 100:.2f}%")
print(f"   Test Loss     : {test_loss:.4f}")

# ─────────────────────────────────────────────
# 7. TRAINING CURVES
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[0].set_title('Accuracy over Epochs')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_title('Loss over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('training_curves.png', dpi=120)
plt.show()
print("[Training curves saved as training_curves.png]")

# ─────────────────────────────────────────────
# 8. SAMPLE PREDICTIONS
# ─────────────────────────────────────────────
print("\n[7] Sample Predictions...")
predictions = model.predict(X_test[:10], verbose=0)
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i])
    pred_label = CLASS_NAMES[np.argmax(predictions[i])]
    true_label = CLASS_NAMES[y_test[i][0]]
    color = 'green' if pred_label == true_label else 'red'
    ax.set_title(f"P: {pred_label}\nA: {true_label}", fontsize=8, color=color)
    ax.axis('off')
plt.suptitle('Predictions (Green=Correct, Red=Wrong)', fontsize=12)
plt.tight_layout()
plt.savefig('predictions.png', dpi=120)
plt.show()
print("[Predictions saved as predictions.png]")

# Save model
model.save('cifar10_cnn_model.h5')
print("\n[Model saved as cifar10_cnn_model.h5]")
print("\n✅ All done!")
