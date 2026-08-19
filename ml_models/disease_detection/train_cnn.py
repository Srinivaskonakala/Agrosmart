import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os
import sys

def build_disease_model(num_classes):
    """
    Builds a CNN model using Transfer Learning on MobileNetV2
    for plant disease detection.
    """
    print(f"Building MobileNetV2 for {num_classes} classes...")
    
    # 1. Load Pre-trained Base Model (exclude the top classification layer)
    # Using 224x224 input shape as it is standard for MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=(224, 224, 3)
    )

    # 2. Freeze the base model to avoid ruining pre-trained weights
    # during initial training.
    base_model.trainable = False

    # 3. Add Custom Classification Layers on top
    x = base_model.output
    x = GlobalAveragePooling2D()(x) # Flatten features
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x) # Prevent overfitting
    
    # Final output layer
    predictions = Dense(num_classes, activation='softmax')(x)

    # 4. Compile Model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_cnn():
    """
    Preprocesses the image dataset, sets up data augmentation,
    and trains the MobileNetV2 CNN model.
    """
    # Assuming datasets sit in 'datasets/plant_leaves/'
    # Expected Structure:
    # datasets/plant_leaves/
    #   ├── Apple_Healthy/
    #   ├── Apple_Black_rot/
    #   ├── Tomato_Healthy/
    #   └── Tomato_Early_blight/
    
    # Using the relative path to navigate out of ml_models/disease_detection/ back up to AgroSmart/datasets
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    dataset_dir = os.path.join(base_dir, 'datasets', 'plant_leaves')
    
    if not os.path.exists(dataset_dir) or not os.listdir(dataset_dir):
         print(f"Error: Dataset not found at {dataset_dir}")
         print("Please place your leaf image folders there before training.")
         # sys.exit(1) # Uncomment to stop the script in a real run if no data

         print("\nCreating dummy directories for demonstration purposes...")
         dummy_classes = ['Apple_Healthy', 'Apple_Black_rot']
         for dc in dummy_classes:
             os.makedirs(os.path.join(dataset_dir, dc), exist_ok=True)
         print(f"Dummy directories created. Note: Model will fail to train without actual images inside {dataset_dir}")
         return

    # Image Preprocessing & Data Augmentation
    # We apply rotations, shifting, and zooming so the model generalizes well
    # to images taken from fields.
    print("Setting up Data Generators...")
    train_datagen = ImageDataGenerator(
        rescale=1./255,             # Normalize pixel values
        rotation_range=20,          # Rotate images up to 20 degrees
        width_shift_range=0.2,      
        height_shift_range=0.2,     
        shear_range=0.2,            
        zoom_range=0.2,             
        horizontal_flip=True,       
        validation_split=0.2        # Split 20% of data for validation
    )

    BATCH_SIZE = 32
    IMAGE_SIZE = (224, 224)

    # Training Data
    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    # Validation Data (Do not alter/augment the validation data, just rescale)
    validation_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    num_classes = train_generator.num_classes
    class_indices = train_generator.class_indices
    print(f"\nFound {num_classes} classes: {class_indices}")

    # Build the Model
    model = build_disease_model(num_classes)
    
    # Save Class Names to a file so the Backend API knows how to decode predictions later
    class_names_path = os.path.join(os.path.dirname(__file__), 'class_indices.json')
    import json
    with open(class_names_path, 'w') as f:
        json.dump(class_indices, f)

    # Define Callbacks
    model_save_path = os.path.join(os.path.dirname(__file__), 'disease_model.h5')
    
    # Only save the best version of the model during epochs
    checkpoint = ModelCheckpoint(
        model_save_path, 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    
    # Stop early if the model stops improving after 5 epochs
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )

    # Start Training Loop
    print("\nStarting Training Strategy...")
    EPOCHS = 20
    
    try:
        history = model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=EPOCHS,
            callbacks=[checkpoint, early_stop]
        )
        print(f"\nTraining Complete! Model saved as 'disease_model.h5' at {model_save_path}")
    except ValueError as e:
         print(f"\n[Training Failed]: {e}")
         print("This generally happens if there are exactly 0 images inside the dummy folders. Please add .jpg leaves to the folders to run fitting.")

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore') # Suppress TF warnings for a cleaner output
    train_cnn()
