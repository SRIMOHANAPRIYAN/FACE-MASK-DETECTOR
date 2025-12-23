import tensorflow as tf
from tensorflow import keras
from keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report  # for metrics

# Configuration
DATASET_PATH = "./dataset"
MODEL_PATH = "./mask_detector_model.h5"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

def create_model():
    """
    Build CNN model for mask detection
    Architecture: Conv layers → Pooling → Dense layers → Classification
    """
    model = models.Sequential([
        # Block 1: Feature extraction
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2: Feature extraction
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3: Feature extraction
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 4: Feature extraction
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and dense layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Output layer: Binary classification
        layers.Dense(2, activation='softmax')
    ])
    
    return model

def train_model():
    """Train the mask detection model"""
    
    print("="*60)
    print("FACE MASK DETECTION MODEL TRAINING")
    print("="*60)
    
    # Create model
    print("\n[1] Creating CNN model...")
    model = create_model()
    model.summary()
    
    # Compile model
    print("\n[2] Compiling model...")
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    # Data augmentation for training
    print("\n[3] Setting up data augmentation...")
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # No augmentation for validation (only rescaling)
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    print("\n[4] Loading training data...")
    train_generator = train_datagen.flow_from_directory(
        f'{DATASET_PATH}/train',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    # Load validation data
    print("\n[5] Loading validation data...")
    validation_generator = val_datagen.flow_from_directory(
        f'{DATASET_PATH}/validation',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        verbose=1,
        save_best_only=True,
        mode='max'
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=3,
        verbose=1,
        restore_best_weights=True
    )
    
    # Train model
    print("\n[6] Training model...")
    print(f"Training on {train_generator.samples} images")
    print(f"Validating on {validation_generator.samples} images")
    
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    
    # Plot training history
    print("\n[7] Plotting training history...")
    plot_history(history)
    
    print("\n" + "="*60)
    print(f"✓ Model trained and saved to: {MODEL_PATH}")
    print("="*60)
    
    return model, history

def evaluate_on_validation(model, validation_generator):
    # Reset generator so it starts from first batch
    validation_generator.reset()

    # Number of validation samples
    n_samples = validation_generator.samples

    # Get predictions for all validation images
    y_prob = model.predict(validation_generator, steps=np.ceil(n_samples / validation_generator.batch_size), verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    # True labels from generator
    y_true = validation_generator.classes

    # Class names in correct order
    class_indices = validation_generator.class_indices
    # e.g. {'with_mask': 0, 'without_mask': 1}
    idx_to_class = {v: k for k, v in class_indices.items()}
    target_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    print("\n" + "="*60)
    print("CLASSIFICATION REPORT (VALIDATION SET)")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

def plot_history(history):
    """Plot training and validation metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Precision
    axes[1, 0].plot(history.history['precision'], label='Train Precision')
    axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Recall
    axes[1, 1].plot(history.history['recall'], label='Train Recall')
    axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
    print("✓ Training history saved as 'training_history.png'")
    plt.show()

if __name__ == "__main__":
    model, history = train_model()