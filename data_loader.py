import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_dir = "/home/abishek-murugan/GUVI/GUVI Projects/aerial-object-classification/classification-datasets/train"
valid_dir = "/home/abishek-murugan/GUVI/GUVI Projects/aerial-object-classification/classification-datasets/test"
test_dir  = "/home/abishek-murugan/GUVI/GUVI Projects/aerial-object-classification/classification-datasets/valid"

train_data = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

valid_data = tf.keras.preprocessing.image_dataset_from_directory(
    valid_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

test_data = tf.keras.preprocessing.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomBrightness(0.2),
])
train_data = train_data.map(
    lambda x, y: (data_augmentation(x, training=True), y)
)

# Normalize (0–1)
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
valid_data = valid_data.map(lambda x, y: (normalization_layer(x), y))
test_data  = test_data.map(lambda x, y: (normalization_layer(x), y))

print("Data Loaded Successfully")
