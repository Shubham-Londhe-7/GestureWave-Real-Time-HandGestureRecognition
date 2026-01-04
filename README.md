# Hand Gesture Recognition Using CNN (LeapGestRecog Dataset)

This project implements a **Hand Gesture Recognition System** using a
**Convolutional Neural Network (CNN)** trained on the **LeapGestRecog dataset**.
The system supports both **offline training** and **real-time hand gesture
recognition using a webcam**, enabling intuitive human–computer interaction.

---

## 📌 Project Objectives

- Recognize and classify different hand gestures from images
- Train a CNN model on a benchmark gesture dataset
- Evaluate model performance using accuracy metrics
- Save the trained model for reuse
- Perform real-time gesture recognition using a webcam
- Enable gesture-based control and interaction

---

## 📊 Dataset Information

**Dataset Name:** LeapGestRecog – Hand Gesture Recognition  
**Source:** Kaggle  
**Link:**  
https://www.kaggle.com/datasets/gti-upm/leapgestrecog

### Dataset Structure

```
LeapGestRecog/
├── 00/
│   ├── 01_palm/
│   ├── 02_l/
│   ├── 03_fist/
│   ├── 04_fist_moved/
│   ├── 05_thumb/
│   ├── 06_index/
│   ├── 07_ok/
│   ├── 08_palm_moved/
│   ├── 09_c/
│   └── 10_down/
├── 01/
├── 02/
└── ...
```

---

## 🧠 Methodology

1. Load and preprocess gesture images
2. Resize and normalize images
3. Encode gesture labels
4. Split dataset into training, validation, and testing sets
5. Train a CNN classifier
6. Evaluate test accuracy
7. Save trained model
8. Perform live gesture recognition using webcam input

---

## 📁 Project Structure

```
Task4/
│
├── HandGestureRecognition.py
├── requirements.txt
│
├── LeapGestRecog/
│   ├── 00/
│   ├── 01/
│   └── ...
│
└── generated_images/
    └── accuracy_plot.png
```

---

## ⚙️ Installation & Setup

### Install Required Libraries

```bash
pip install -r requirements.txt
```

### Download Dataset

- Download the dataset from Kaggle
- Extract it into the project directory
- Ensure the folder name is `LeapGestRecog`

---

## ▶️ How to Run the Program

```bash
python HandGestureRecognition.py
```

### Runtime Flow

- Model is trained and evaluated
- Accuracy graph is saved
- Webcam opens automatically
- Detected gesture is displayed on screen
- Press **Q** to exit webcam

---

## 📈 Evaluation

- Accuracy score on test dataset
- Training vs validation accuracy plot

---

## 💾 Model Persistence

- The trained CNN model is saved as:
  ```
  hand_gesture_cnn.keras
  ```

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## 🎓 Academic Relevance

This project is suitable for:
- Machine Learning Laboratory
- Computer Vision Laboratory
- Human Computer Interaction (HCI)
- Mini Project
- SPPU Practical Examination

---

## 👨‍💻 Author

**Shubham Londhe**  
Date: 10/11/2025

---

## ✅ Conclusion

This project demonstrates a complete pipeline for hand gesture recognition,
combining deep learning-based image classification with real-time webcam
inference for intuitive human–computer interaction.
