import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
import pandas as pd
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
from sklearn.metrics import classification_report, accuracy_score

# Load model and class labels
model = tf.keras.models.load_model("car_brand_model.h5")
class_labels = np.load("class_labels.npy")

test_root = 'dataset/test'
all_preds = []
all_truths = []
file_names = []

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(299, 299))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    preds = model.predict(img_array)
    return class_labels[np.argmax(preds)]

# Walk through subfolders and collect predictions + ground truths
for root, _, files in os.walk(test_root):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            full_path = os.path.join(root, file)
            true_label = os.path.basename(os.path.dirname(full_path))
            pred_label = predict_image(full_path)

            all_preds.append(pred_label)
            all_truths.append(true_label)
            file_names.append(os.path.relpath(full_path, test_root))

# Save to CSV
df = pd.DataFrame({
    'filename': file_names,
    'true_class': all_truths,
    'predicted_class': all_preds
})
df.to_csv("test_evaluation.csv", index=False)

# Print evaluation metrics
print("✅ Evaluation complete!")
print("Accuracy:", accuracy_score(all_truths, all_preds))
print("\nClassification Report:\n")
print(classification_report(all_truths, all_preds, zero_division=0))
