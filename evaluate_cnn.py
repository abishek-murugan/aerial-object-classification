import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import test_data

# Load model
model = tf.keras.models.load_model("transfer_model.h5")

y_true = []
y_pred = []

for images, labels in test_data:
    predictions = model.predict(images)
    predictions = (predictions > 0.5).astype(int)
    
    y_true.extend(labels.numpy())
    y_pred.extend(predictions)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)

