import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, ResNet50V2
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from sklearn.utils import class_weight
import collections

# Set random seed for reproducibility
tf.random.set_seed(42)

# Model parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 30

def create_model(num_classes):
    # Load pre-trained ResNet50V2 model (no top layers)
    base_model = ResNet50V2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Create new model on top
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def unfreeze_model(model, num_layers=30):
    """Unfreeze the last num_layers layers of the model for fine-tuning"""
    base_model = model.layers[0]
    base_model.trainable = True
    
    # Freeze all layers except the last num_layers
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
        
    return model

# Enhanced Data Augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.3),
    layers.RandomZoom(0.3),
    layers.RandomContrast(0.3),
    # Use tf.image.random_brightness wrapped in a Lambda layer instead of RandomBrightness
    layers.Lambda(lambda x: tf.image.random_brightness(x, 0.2)),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
])

# Normalization layer to standardize pixel values
normalization_layer = layers.Rescaling(1./255)

def prepare_dataset(data_dir, augment=False):
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    # Store class names and get labels for class weight calculation
    class_names = dataset.class_names
    
    # Normalize the data
    dataset = dataset.map(
        lambda x, y: (normalization_layer(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Apply augmentation if specified
    if augment:
        dataset = dataset.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    # Enable prefetching
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset, class_names

def get_class_weights(dataset):
    """Calculate class weights to handle class imbalance"""
    y_true = []
    # Extract labels from the dataset
    for _, labels in dataset.as_numpy_iterator():
        y_true.extend(labels)  # Use extend instead of append since labels is a batch
    
    # Calculate class weights
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_true),
        y=np.array(y_true)
    )
    
    return dict(enumerate(class_weights))

# Load datasets
print("Loading training dataset...")    
train_ds, train_class_names = prepare_dataset("/home/cnn/Datasets/train", augment=True)

print("Loading validation dataset...")    
val_ds, val_class_names = prepare_dataset("/home/cnn/Datasets/valid", augment=False)

print("Loading test dataset...")    
test_ds, test_class_names = prepare_dataset("/home/cnn/Datasets/test", augment=False)

# Get number of classes
num_classes = len(train_class_names)
print(f"Number of classes: {num_classes}")
print(f"Class names: {train_class_names}")

# Print some dataset stats
print(f"\nExtract shape (for input dimension reference):")
for images, labels in train_ds.take(1):
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")

# Calculate class weights to handle imbalance
print("\nCalculating class weights for balanced training...")
class_weights = get_class_weights(train_ds)
print(f"Class weights: {class_weights}")

# Create and compile model
model = create_model(num_classes)

# Initial model compilation with a conservative learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top2_accuracy')]
)

# Model summary
model.summary()

# Training callbacks
callbacks = [
    # Early stopping to prevent overfitting
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True
    ),
    # Learning rate reduction when plateauing
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.4,
        patience=3,
        min_lr=0.000005,
        verbose=1
    ),
    # Save the best model
    tf.keras.callbacks.ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    # TensorBoard for better visualization
    tf.keras.callbacks.TensorBoard(
        log_dir='./logs',
        histogram_freq=1
    )
]

# Phase 1: Train with frozen base model
print("\nPhase 1: Training with frozen base model layers...")
initial_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,  # Initial training epochs
    callbacks=callbacks,
    class_weight=class_weights
)

# Phase 2: Fine-tuning - unfreeze some layers and train with lower learning rate
print("\nPhase 2: Fine-tuning the model...")
model = unfreeze_model(model)

# Recompile the model with a lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top2_accuracy')]
)

# Reset callbacks for fine-tuning
fine_tune_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=0.000001,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        'best_model_fine_tuned.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
]

# Continue training with fine-tuning
fine_tune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS - 10,  # Remaining epochs
    callbacks=fine_tune_callbacks,
    class_weight=class_weights
)

# Combine histories
history = initial_history

for k in fine_tune_history.history:
    history.history[k].extend(fine_tune_history.history[k])

# Evaluate model on test set
print("\nEvaluating on test set...")
test_results = model.evaluate(test_ds)
print(f"\nTest accuracy: {test_results[1]:.4f}")
print(f"Top-2 accuracy: {test_results[2]:.4f}")

# Save final model
model.save('plant_disease_model_final.h5')

# Enhanced visualization with confusion matrix
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Create directory for visualizations
if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

# Plot training history
plt.figure(figsize=(16, 8))

# Plot training & validation accuracy
plt.subplot(2, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(['Train', 'Validation'], loc='lower right')

# Plot training & validation loss
plt.subplot(2, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(['Train', 'Validation'], loc='upper right')

# Plot learning rate if you used a callback that recorded it
plt.subplot(2, 2, 3)
plt.plot(history.history['top2_accuracy'])
plt.plot(history.history['val_top2_accuracy'])
plt.title('Top-2 Accuracy')
plt.ylabel('Top-2 Accuracy')
plt.xlabel('Epoch')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(['Train', 'Validation'], loc='lower right')

# Plot learning rate if available (from LR scheduler)
if 'lr' in history.history:
    plt.subplot(2, 2, 4)
    plt.semilogy(history.history['lr'])
    plt.title('Learning Rate')
    plt.ylabel('Learning Rate (log scale)')
    plt.xlabel('Epoch')
    plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('visualizations/training_history.png')
plt.close()

# Generate confusion matrix
print("\nGenerating confusion matrix...")
y_pred_list = []
y_true_list = []

# Get predictions
for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    y_pred_list.append(np.argmax(predictions, axis=1))
    y_true_list.append(labels.numpy())

y_pred = np.concatenate(y_pred_list)
y_true = np.concatenate(y_true_list)

# Create confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=train_class_names, yticklabels=train_class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig('visualizations/confusion_matrix.png')
plt.close()

# Generate classification report
cr = classification_report(y_true, y_pred, target_names=train_class_names, output_dict=True)

# Save classification report as text file
with open('visualizations/classification_report.txt', 'w') as f:
    f.write(classification_report(y_true, y_pred, target_names=train_class_names))
    
# Save final model
model.save('plant_disease_model_improved.h5')

print("\nTraining completed!")
print("Model saved as 'plant_disease_model_improved.h5'")
print("Training history plot saved as 'visualizations/training_history.png'")
print("Confusion matrix saved as 'visualizations/confusion_matrix.png'")
print("Classification report saved as 'visualizations/classification_report.txt'")

# Display the best results
best_val_acc = max(history.history['val_accuracy'])
best_val_acc_epoch = history.history['val_accuracy'].index(best_val_acc) + 1
print(f"\nBest validation accuracy: {best_val_acc:.4f} (epoch {best_val_acc_epoch})")
print(f"Final test accuracy: {test_results[1]:.4f}")
print(f"Final top-2 accuracy: {test_results[2]:.4f}")

# Save a model summary to file
with open('visualizations/model_summary.txt', 'w') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))