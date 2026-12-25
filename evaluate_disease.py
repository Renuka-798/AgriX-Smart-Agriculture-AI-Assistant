
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset location
dataset_path = "datasets/PlantVillage"

# Use the same preprocessing and validation split as training
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

# Load validation images
validation_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Load your existing trained model
model = tf.keras.models.load_model(
    "trained_models/disease_model.keras"
)

# Display class information
print("\nDisease classes:")
for class_name, class_index in validation_generator.class_indices.items():
    print(class_index, ":", class_name)

print("\nModel output classes:", model.output_shape[-1])
print("Validation images:", validation_generator.samples)

# Evaluate the saved model
loss, accuracy = model.evaluate(
    validation_generator,
    verbose=1
)

print("\n========== DISEASE MODEL RESULTS ==========")
print("Validation Loss:", round(loss, 4))
print("Validation Accuracy:", round(accuracy * 100, 2), "%")
print("===========================================")
