from tensorflow import keras
from tensorflow.keras import layers

# Listing 8.9 Using image_dataset_from_directory to read images
train_dataset = keras.utils.image_dataset_from_directory(
    'data/cats_and_dogs_small/train',
    image_size=(180, 180),
    batch_size=32)
validation_dataset = keras.utils.image_dataset_from_directory(
    'data/cats_and_dogs_small/validation',
    image_size=(180, 180),
    batch_size=32)
test_dataset = keras.utils.image_dataset_from_directory(
    'data/cats_and_dogs_small/test',
    image_size=(180, 180),
    batch_size=32)

# Listing 8.14 - Define a data augmentation stage to add to an image model
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.2),
    ]
)

#Listing 8.16 Defining a new convnet that includes image augmentation and dropout

inputs = keras.Input(shape=(180,180,3))
x = data_augmentation(inputs)
x = layers.Rescaling(1./255)(x)
x = layers.Conv2D(filters=32, kernel_size=3, activation='relu')(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=64, kernel_size=3, activation='relu')(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=128, kernel_size=3, activation='relu')(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=256, kernel_size=3, activation='relu')(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=256, kernel_size=3, activation='relu')(x)
x = layers.Flatten()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)
model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(loss='binary_crossentropy', metrics=['accuracy'], optimizer='rmsprop')

# Listing 8.17 Training the regularized convne
# Let's train the model using data augmentation and dropout. Because we expect overfitting to occur.
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath='convnet_from_scratch_with_augmentation.keras',
        save_best_only=True,
        monitor='val_loss')
]

history = model.fit(
    train_dataset,
    epochs=100,
    validation_data=validation_dataset,
    callbacks=callbacks
)

# Listing 8.18 Evaluating the model on the test se
test_model = keras.models.load_model('convnet_from_scratch_with_augmentation.keras')
test_loss, test_acc = test_model.evaluate(test_dataset)
print(f'Test accuracy: {test_acc:.3f}')