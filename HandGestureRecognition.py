#############################################################################################################
# Required Python Packages
#############################################################################################################
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


#############################################################################################################
# File Paths
#############################################################################################################
DATASET_PATH = "LeapGestRecog"          # Kaggle dataset root folder
MODEL_PATH = "hand_gesture_cnn.keras"   # Modern Keras format
IMAGE_DIR = "generated_images"


#############################################################################################################
# Constants
#############################################################################################################
IMG_SIZE = 64
MAX_IMAGES_PER_GESTURE = 300   # Limit for speed (important)


#############################################################################################################
# Function name :       create_image_directory
# Description :         Create directory to store generated plots
#############################################################################################################
def create_image_directory():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"\nImage directory created : {IMAGE_DIR}")
    else:
        print(f"\nImage directory already exists : {IMAGE_DIR}")


#############################################################################################################
# Function name :       save_plot
# Description :         Save matplotlib plot into image directory
#############################################################################################################
def save_plot(filename):
    plt.savefig(os.path.join(IMAGE_DIR, filename), dpi=300, bbox_inches="tight")
    print(f"Plot saved : {filename}")


#############################################################################################################
# Function name :       load_dataset
# Description :         Load LeapGestRecog dataset (correct structure)
#############################################################################################################
def load_dataset(dataset_path):
    images = []
    labels = []

    print("\nLoading dataset...")

    for subject in os.listdir(dataset_path):
        subject_path = os.path.join(dataset_path, subject)
        if not os.path.isdir(subject_path):
            continue

        for gesture in os.listdir(subject_path):
            gesture_path = os.path.join(subject_path, gesture)
            if not os.path.isdir(gesture_path):
                continue

            files = os.listdir(gesture_path)[:MAX_IMAGES_PER_GESTURE]

            for file in files:
                img_path = os.path.join(gesture_path, file)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(gesture)

    if len(images) == 0:
        raise ValueError("No images loaded! Check LeapGestRecog folder structure.")

    images = np.array(images, dtype="float32") / 255.0
    labels = np.array(labels)

    print(f"Total images loaded: {len(images)}")
    return images, labels


#############################################################################################################
# Function name :       encode_labels
# Description :         Encode gesture labels
#############################################################################################################
def encode_labels(labels):
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    onehot = to_categorical(encoded)
    return onehot, encoder


#############################################################################################################
# Function name :       build_model
# Description :         Build CNN model
#############################################################################################################
def build_model(num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(2,2),

        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


#############################################################################################################
# Function name :       train_model
# Description :         Train CNN model
#############################################################################################################
def train_model(model, X_train, y_train, X_val, y_val):
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=32,
        verbose=1
    )
    return history


#############################################################################################################
# Function name :       plot_accuracy
# Description :         Plot training & validation accuracy
#############################################################################################################
def plot_accuracy(history):
    plt.figure(figsize=(8,6))
    plt.plot(history.history['accuracy'], label="Train Accuracy")
    plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    save_plot("accuracy_plot.png")
    plt.show()


#############################################################################################################
# Function name :       run_live_gesture_recognition
# Description :         Live webcam gesture recognition
#############################################################################################################
def run_live_gesture_recognition(model_path, label_encoder):
    print("\nStarting LIVE hand gesture recognition...")
    print("Press 'Q' to exit camera.")

    model = tf.keras.models.load_model(model_path)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)
        class_id = np.argmax(prediction)
        gesture_name = label_encoder.inverse_transform([class_id])[0]

        cv2.putText(
            frame,
            f"Gesture: {gesture_name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Hand Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


#############################################################################################################
# Function name :       main
# Description :         Program execution starts here
#############################################################################################################
def main():
    border = "-" * 120
    print(border)
    print(" " * 30 + "HAND GESTURE RECOGNITION USING CNN")
    print(border)

    create_image_directory()

    X, y = load_dataset(DATASET_PATH)
    y, encoder = encode_labels(y)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    model = build_model(num_classes=y.shape[1])
    history = train_model(model, X_train, y_train, X_val, y_val)

    plot_accuracy(history)

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {acc * 100:.2f}%")

    model.save(MODEL_PATH)
    print(f"\nModel saved as {MODEL_PATH}")

    # 🔥 LIVE CAMERA MODE
    run_live_gesture_recognition(MODEL_PATH, encoder)

    print(border)
    print(" " * 45 + "PROGRAM TERMINATED")
    print(border)


#############################################################################################################
# Application Starter
#############################################################################################################
if __name__ == "__main__":
    main()
