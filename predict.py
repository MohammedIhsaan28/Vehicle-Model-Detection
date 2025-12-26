import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
import cv2

# Load the trained model and class labels
model = tf.keras.models.load_model("car_brand_model.h5")
class_labels = np.load("class_labels.npy")

# Path to your new image
img_path = "chevorek.jpeg"  # change this to your image path

def predict_and_show(img_path):
    # Load and preprocess for prediction
    img = image.load_img(img_path, target_size=(299, 299))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array, verbose=0)
    predicted_class = class_labels[np.argmax(preds)]

    print(f"✅ Prediction for '{img_path}': {predicted_class}")

    # Load original image for display
    img_cv = cv2.imread(img_path)
    cv2.putText(img_cv, predicted_class, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("Prediction", img_cv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

predict_and_show(img_path)
