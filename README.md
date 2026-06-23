# Real-Time Face Mask Detection System

This repository contains a complete, production-ready Real-Time Face Mask Detection system. Built using **Python**, **TensorFlow/Keras**, **OpenCV**, and **Tkinter**, it uses a Convolutional Neural Network (CNN) to detect and classify human faces in real time from a webcam stream into two categories:
1. **Mask** (Green border, safe status)
2. **No Mask** (Red border, caution status)

---

## Folder Structure

```text
FaceMaskDetection/
├── dataset/
│   ├── train/
│   │   ├── with_mask/        # Training images of people wearing masks
│   │   └── without_mask/     # Training images of people without masks
│   ├── test/
│   │   ├── with_mask/        # Testing/Validation images with masks
│   │   └── without_mask/     # Testing/Validation images without masks
├── models/                   # Folder reserved for model architecture drafts
├── requirements.txt          # Python package dependencies
├── generate_dummy_dataset.py # Helper script to generate synthetic test dataset
├── train_model.py            # Deep learning model training script
├── detect_mask.py            # Tkinter GUI real-time webcam detector script
├── README.md                 # Project documentation
└── saved_model.h5            # Saved neural network model (generated after training)
```

---

## Features

- **Tkinter GUI**: A user-friendly desktop dashboard interface containing **Start Detection**, **Stop Detection**, and **Exit Application** buttons.
- **Real-Time Classification**: Live webcam frame acquisition, pre-processing, and neural network inference within ~15ms intervals.
- **Accurate Face Localization**: Integrates OpenCV's pre-trained Haar Cascade classifier to isolate faces before running the mask detector.
- **Visual Overlays**: Displays bounding box overlays with class name and real-time prediction confidence score (%).
- **Data Augmentation**: Employs Keras' `ImageDataGenerator` to artificially expand the training dataset (shifts, zooms, flips) to enhance model generalization.

---

## Technologies Used

- **Python**: Core programming language.
- **TensorFlow & Keras**: Designing, training, and running the CNN classifier.
- **OpenCV (cv2)**: Accessing webcam feed, image manipulations, and Haar Cascade face detection.
- **Tkinter**: Designing the modern Dark Mode user interface.
- **NumPy**: Matrix/Array processing for image data.
- **Matplotlib**: Generating training accuracy and loss charts.
- **scikit-learn**: Used for evaluating datasets and scientific calculations.

---

## Installation & Setup

Follow these steps to set up the environment and run the application:

### 1. Clone the repository / Open folder
Open the `FaceMaskDetection` project directory in your terminal or IDE.

### 2. Install Dependencies
Run the installation command to fetch all required libraries:
```bash
pip install -r requirements.txt
```
Alternatively, install them individually:
```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn pillow
```

---

## How to Run the Project

### Step 1: Set Up the Dataset
You can place real face images in the corresponding folders under `dataset/train/` and `dataset/test/`. 
Alternatively, to test the pipeline immediately, run our synthetic generator to create simulated training and testing images:
```bash
python generate_dummy_dataset.py
```

### Step 2: Train the CNN Model
Run the model training script to train the neural network. This will read files from the `dataset` directory, train for 20 epochs, plot performance graphs (`training_history.png`), and save the trained weights:
```bash
python train_model.py
```

### Step 3: Launch Real-Time Detection
Once the model is successfully trained and `saved_model.h5` is created in the root folder, launch the Tkinter GUI:
```bash
python detect_mask.py
```
- Click **Start Detection** to boot your webcam feed.
- Click **Stop Detection** to pause the feed.
- Click **Exit Application** to close the window safely.

---

## Future Enhancements
- **Advanced Backbone Network**: Integrate pre-trained state-of-the-art models like MobileNetV2 or ResNet50 using transfer learning for higher accuracy.
- **Multiple Face Detection Optimization**: Utilize MTCNN or Single Shot MultiBox Detector (SSD) for faster face detection in crowded frames.
- **Audio Alarm Alerting**: Trigger an automated sound alarm or email alert when a person without a mask is detected.
