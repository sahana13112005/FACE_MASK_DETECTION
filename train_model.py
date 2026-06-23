# train_model.py
# This script trains a convolutional neural network (CNN) model on a real Kaggle dataset
# to classify faces as either 'with_mask' or 'without_mask'.

import os
# Suppress TensorFlow warning logs for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import kagglehub

# 1. Download/Get Kaggle Dataset Path
print("Checking and downloading real face mask dataset from Kaggle...")
kaggle_path = kagglehub.dataset_download("belsonraja/face-mask-dataset-with-and-without-mask")
print("Path to Kaggle dataset files:", kaggle_path)

# Build absolute path to the dataset directory containing with_mask and without_mask
DATASET_DIR = os.path.join(kaggle_path, "facemask-dataset", "dataset")
print(f"Target dataset directory: {DATASET_DIR}")

# 2. Define Constants
IMG_WIDTH = 224
IMG_HEIGHT = 224
BATCH_SIZE = 32
EPOCHS = 20

# 3. Data Generators with Train/Validation Split
# Since the dataset doesn't have separate train/test folders, we use 'validation_split=0.2'
datagen = ImageDataGenerator(
    rescale=1.0/255.0,           # Normalize pixel values to [0, 1]
    rotation_range=20,           # Augmentation: Random rotations
    width_shift_range=0.1,       # Augmentation: Random horizontal shifts
    height_shift_range=0.1,      # Augmentation: Random vertical shifts
    shear_range=0.15,            # Augmentation: Shear mappings
    zoom_range=0.15,             # Augmentation: Random zooms
    horizontal_flip=True,        # Augmentation: Flip images horizontally
    fill_mode="nearest",         # Augmentation: Empty space pixel fill strategy
    validation_split=0.2         # Allocate 20% of images for validation/testing
)

# Generate training subset (80% of data)
train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",           # Specify training subset
    shuffle=True
)

# Generate validation subset (20% of data)
validation_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",         # Specify validation subset
    shuffle=False
)

# Verify class mappings
print(f"Class Mapping: {train_generator.class_indices}")

# 4. CNN Model Architecture
model = Sequential([
    # First Conv Block
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Second Conv Block
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Third Conv Block
    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Flatten & Fully Connected Dense Layers
    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.5), # Regularization to prevent overfitting
    
    # Output Sigmoid node for binary classification
    Dense(1, activation="sigmoid")
])

# Print layer summary
model.summary()

# 5. Compile Model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 6. Train Model
print("\nStarting model training on Kaggle dataset...")
history = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator),
    validation_data=validation_generator,
    validation_steps=len(validation_generator),
    epochs=EPOCHS
)

# 7. Save Model to models/saved_model.h5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

model_save_path = os.path.join(MODELS_DIR, "saved_model.h5")
model.save(model_save_path)
print(f"\nModel training finished and saved to: {model_save_path}")

# 8. Plot Accuracy/Loss Graphs
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(EPOCHS)

plt.figure(figsize=(12, 6))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy', color='green')
plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='blue')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss', color='red')
plt.plot(epochs_range, val_loss, label='Validation Loss', color='purple')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')

plot_path = os.path.join(BASE_DIR, "training_history.png")
plt.tight_layout()
plt.savefig(plot_path)
print(f"Training accuracy/loss graphs saved to: {plot_path}")
plt.show()
