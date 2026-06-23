# detect_mask.py
# This script runs a real-time Face Mask Detection system with a Tkinter GUI.
# It captures video from the webcam, detects faces using a Haar Cascade,
# classifies them using the trained model, and draws colored bounding boxes on the video feed.

import os
# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import tensorflow as tf
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

class FaceMaskDetectorGUI:
    def __init__(self, window):
        self.window = window
        self.window.title("Face Mask Detection System")
        self.window.geometry("800x680")
        self.window.configure(bg="#121212") # Sleek modern dark background
        
        # Load Haar Cascade for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_classifier = cv2.CascadeClassifier(cascade_path)
        if self.face_classifier.empty():
            print("Warning: Failed to load Haar Cascade Face Classifier!")

        # Load Trained Model
        self.model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "saved_model.h5")
        self.model = None
        if os.path.exists(self.model_path):
            try:
                self.model = tf.keras.models.load_model(self.model_path)
                print("Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print("Warning: models/saved_model.h5 not found! Please run train_model.py first.")

        # State variables
        self.video_source = 0 # Default webcam index
        self.vid = None
        self.is_detecting = False

        # Setup Styling & UI Elements
        self.setup_ui()

    def setup_ui(self):
        """Builds a premium, styled user interface using Tkinter."""
        # Custom styles for ttk widgets
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton', font=('Helvetica', 12, 'bold'), background='#1e1e2e', foreground='#ffffff', borderwidth=0)
        style.map('TButton', background=[('active', '#313244')])

        # Title Label
        title_label = tk.Label(
            self.window, 
            text="Real-Time Face Mask Detector", 
            font=("Helvetica", 24, "bold"), 
            bg="#121212", 
            fg="#00E676" # Vibrant Neon Green
        )
        title_label.pack(pady=15)

        # Video Panel Container
        self.video_frame = tk.Frame(self.window, width=640, height=480, bg="#1a1a1a", bd=2, relief="solid")
        self.video_frame.pack(pady=10)
        
        # Label to display video frames
        self.video_label = tk.Label(self.video_frame, bg="#1a1a1a")
        self.video_label.pack()

        # Display placeholder text initially
        self.show_placeholder()

        # Button Control Panel
        self.control_panel = tk.Frame(self.window, bg="#121212")
        self.control_panel.pack(pady=15)

        # Start Button
        self.start_btn = tk.Button(
            self.control_panel, 
            text="Start Detection", 
            font=("Helvetica", 12, "bold"),
            bg="#00E676", # Green
            fg="#000000",
            activebackground="#00C853",
            padx=15, 
            pady=8, 
            bd=0,
            cursor="hand2",
            command=self.start_detection
        )
        self.start_btn.grid(row=0, column=0, padx=15)

        # Stop Button
        self.stop_btn = tk.Button(
            self.control_panel, 
            text="Stop Detection", 
            font=("Helvetica", 12, "bold"),
            bg="#FF1744", # Red
            fg="#ffffff",
            activebackground="#D50000",
            padx=15, 
            pady=8, 
            bd=0,
            cursor="hand2",
            command=self.stop_detection
        )
        self.stop_btn.grid(row=0, column=1, padx=15)

        # Exit Button
        self.exit_btn = tk.Button(
            self.control_panel, 
            text="Exit Application", 
            font=("Helvetica", 12, "bold"),
            bg="#37474F", # Dark Slate
            fg="#ffffff",
            activebackground="#263238",
            padx=15, 
            pady=8, 
            bd=0,
            cursor="hand2",
            command=self.exit_app
        )
        self.exit_btn.grid(row=0, column=2, padx=15)

    def show_placeholder(self):
        """Displays a clean placeholder message on the video panel."""
        placeholder_text = (
            "Webcam Feed Offline\n\n"
            "1. Run 'train_model.py' to generate 'saved_model.h5'\n"
            "2. Click 'Start Detection' to open webcam"
        )
        # Create an image containing the placeholder text
        img = np.zeros((480, 640, 3), dtype=np.uint8) + 26 # dark background
        
        # Split text by lines and render
        y_offset = 180
        for line in placeholder_text.split('\n'):
            cv2.putText(img, line, (40, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
            y_offset += 35
            
        self.display_image_in_label(img)

    def start_detection(self):
        """Initializes the webcam stream and starts frame processing loop."""
        if not self.is_detecting:
            # Check if model is loaded
            if self.model is None:
                # Attempt to load model again in case user trained it in the meantime
                if os.path.exists(self.model_path):
                    try:
                        self.model = tf.keras.models.load_model(self.model_path)
                    except Exception as e:
                        messagebox.showerror("Error", f"Could not load saved_model.h5: {e}")
                        return
                else:
                    messagebox.showwarning(
                        "Model Missing", 
                        "No trained model found! Please run 'train_model.py' to train and save the model first."
                    )
                    return

            self.vid = cv2.VideoCapture(self.video_source)
            if not self.vid.isOpened():
                messagebox.showerror("Error", "Unable to open webcam / camera source.")
                return
            
            self.is_detecting = True
            self.update_frame()
            print("Webcam detection started.")

    def stop_detection(self):
        """Stops the webcam stream and resets to placeholder screen."""
        if self.is_detecting:
            self.is_detecting = False
            if self.vid:
                self.vid.release()
                self.vid = None
            self.show_placeholder()
            print("Webcam detection stopped.")

    def update_frame(self):
        """Main loop that grabs frames, detects faces, predicts mask class, and updates GUI."""
        if self.is_detecting and self.vid:
            ret, frame = self.vid.read()
            if ret:
                # Mirror the frame horizontally for standard selfie orientation
                frame = cv2.flip(frame, 1)
                
                # Convert to grayscale for face detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect faces in the frame
                faces = self.face_classifier.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5, 
                    minSize=(60, 60)
                )

                for (x, y, w, h) in faces:
                    # Extract face Region of Interest (ROI)
                    face_roi = frame[y:y+h, x:x+w]
                    
                    # Preprocess face for model input:
                    # 1. Convert BGR to RGB (TensorFlow expects RGB images)
                    face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                    # 2. Resize to 224x224 as required by the model architecture
                    face_resized = cv2.resize(face_rgb, (224, 224))
                    # 3. Normalize pixel values to [0.0, 1.0]
                    face_normalized = face_resized / 255.0
                    # 4. Expand dimensions to create batch shape: (1, 224, 224, 3)
                    face_batch = np.expand_dims(face_normalized, axis=0)

                    # Run inference using loaded model
                    prediction = self.model.predict(face_batch, verbose=0)[0][0]
                    
                    # Determine class and confidence
                    # Class indices mapping from generator:
                    # with_mask is typically 0, without_mask is 1
                    # (Verify model's training class_indices if classes swap)
                    # For safety, let's look at sigmoid threshold of 0.5.
                    # Standard flow: if prediction < 0.5, class is with_mask.
                    if prediction < 0.5:
                        label = "Mask"
                        confidence = (1 - prediction) * 100
                        color = (0, 255, 0) # Green (BGR)
                    else:
                        label = "No Mask"
                        confidence = prediction * 100
                        color = (0, 0, 255) # Red (BGR)

                    # Draw bounding box around the detected face
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                    
                    # Create display string (e.g., "Mask: 98.4%")
                    display_text = f"{label}: {confidence:.2f}%"
                    
                    # Place label text background rectangle
                    (text_w, text_h), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x, y - text_h - 15), (x + text_w + 10, y), color, -1)
                    
                    # Draw label text on frame
                    cv2.putText(
                        frame, 
                        display_text, 
                        (x + 5, y - 8), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, 
                        (255, 255, 255) if color == (0, 0, 255) or color == (0, 255, 0) else (0, 0, 0), 
                        2
                    )

                # Convert output frame to standard RGB color space
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.display_image_in_label(rgb_frame)

            # Schedule the next frame refresh in 15ms (~60 FPS)
            self.window.after(15, self.update_frame)

    def display_image_in_label(self, img_array):
        """Converts an image array to PIL ImageTk format and displays it on the Tk Label."""
        pil_img = Image.fromarray(img_array)
        img_tk = ImageTk.PhotoImage(image=pil_img)
        self.video_label.img_tk = img_tk
        self.video_label.configure(image=img_tk)

    def exit_app(self):
        """Gracefully turns off webcam and closes application."""
        self.stop_detection()
        self.window.destroy()

# Main Entry Point
if __name__ == "__main__":
    root = tk.Tk()
    app = FaceMaskDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.exit_app)
    root.mainloop()
