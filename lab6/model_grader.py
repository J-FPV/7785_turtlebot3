#!/usr/bin/env python3
import os
import sys
import argparse
import csv
import cv2
import pickle
import numpy as np

# ------------------------------------------------------------------------------
#                  DO NOT MODIFY FUNCTION NAMES OR ARGUMENTS
# ------------------------------------------------------------------------------

def initialize_model(model_path=None):
    """
    Load and return your trained model.
    """
    if model_path is None:
        raise ValueError("model_path must be provided (path to .pkl from training).")
    with open(model_path, "rb") as f:
        blob = pickle.load(f)
    return blob["model"]

# ---------- feature extractor (same as training) ----------
def _center_crop(img, frac=0.75):
    h, w = img.shape[:2]; ch, cw = int(h*frac), int(w*frac)
    y0 = (h - ch)//2; x0 = (w - cw)//2
    return img[y0:y0+ch, x0:x0+cw]

def _hsv_hist(img, bins=(8,8,8)):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv],[0,1,2],None,bins,[0,180,0,256,0,256])
    return cv2.normalize(hist, None).flatten()

def _sobel_mag_hist(img, bins=32):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F,1,0,ksize=3); gy = cv2.Sobel(gray, cv2.CV_32F,0,1,ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h = cv2.calcHist([mag],[0],None,[bins],[0,256]).flatten()
    return h/(h.sum()+1e-6)

def _extract_features(bgr):
    img = _center_crop(bgr, 0.75)
    img = cv2.resize(img, (128,128))
    return np.hstack([_hsv_hist(img), _sobel_mag_hist(img)]).astype(np.float32)

def predict(model, image):
    """
    Return an int label in {0..5}.
    """
    # Ensure BGR for OpenCV ops; if grader already provides BGR this no-ops visually.
    if image.ndim == 3 and image.shape[2] == 3:
        bgr = image  # assume cv2.imread -> BGR
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    x = _extract_features(bgr).reshape(1, -1)
    yhat = model.predict(x)[0]
    return int(yhat)

# ------------------------------------------------------------------------------
#                      DO NOT MODIFY ANY CODE BELOW THIS LINE
# ------------------------------------------------------------------------------

def load_validation_data(data_path):
    """
    Load validation images and labels from the given directory.
    Expects a 'labels.txt' file in the directory and images in .png format.
    
    Args:
        data_path (str): Path to the validation dataset.
    
    Returns:
        list of tuples: Each tuple contains (image_path, true_label)
    """
    labels_file = os.path.join(data_path, "labels.txt")
    data = []
    with open(labels_file, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            # Assumes row[0] is the image filename (without extension) and row[1] is the label.
            image_file = os.path.join(data_path, row[0] + ".png")  # Modify if images use a different extension.
            data.append((image_file, int(row[1])))
    return data

def evaluate_model(model, validation_data):
    """
    Evaluate the model on the validation dataset.
    Computes and prints the confusion matrix and overall accuracy.
    
    Args:
        model: The model object.
        validation_data (list): List of tuples (image_path, true_label).
    """
    num_classes = 6  # Number of classes (adjust if needed)
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int32)
    correct = 0
    total = len(validation_data)
    
    for image_path, true_label in validation_data:
        # Read the image
        image = cv2.imread(image_path)
        if image is None:
            print("Warning: Could not load image:", image_path)
            continue
        # Get the predicted label using the student's implementation.
        predicted_label = predict(model, image)
        
        if predicted_label == true_label:
            correct += 1
        confusion_matrix[true_label][predicted_label] += 1
        print(f"Image: {os.path.basename(image_path)} - True: {true_label}, Predicted: {predicted_label}")
    
    accuracy = correct / total if total > 0 else 0
    print("\nTotal accuracy:", accuracy)
    print("Confusion Matrix:")
    print(confusion_matrix)

def main():
    parser = argparse.ArgumentParser(description="Model Grader for Lab 6")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to the validation dataset directory (must contain labels.txt and images)")
    parser.add_argument("--model_path", type=str, required=False,
                        help="Path to the trained model file (if applicable)")
    args = parser.parse_args()
    
    # Path to the validation dataset directory from command line argument.
    VALIDATION_DATASET_PATH = args.data_path

    # Path to the trained model file from command line argument.
    MODEL_PATH = args.model_path
    
    # Load validation data.
    validation_data = load_validation_data(VALIDATION_DATASET_PATH)
    
    # Initialize the model using the student's implementation.
    model = initialize_model(MODEL_PATH) if MODEL_PATH else initialize_model()
    
    # Evaluate the model on the validation dataset.
    evaluate_model(model, validation_data)

if __name__ == "__main__":
    main()
