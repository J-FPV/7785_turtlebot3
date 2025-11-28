import os
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import argparse

IMG_SIZE = 224

def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, checkpoint['num_classes'])
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()
    return model

def preprocess_image(image_path):
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    return transform(pil_image).unsqueeze(0)

def predict_single_image(model, image_tensor, device):
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_class = logits.argmax(1).item()
        confidence = probs[0][pred_class].item()
        all_probs = probs[0].cpu().numpy()
    return pred_class, confidence, all_probs

def inference(model_path, image_path, class_names=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    image_tensor = preprocess_image(image_path)
    pred_class, confidence, all_probs = predict_single_image(model, image_tensor, device)
    
    print(f"Predicted class: {pred_class}")
    if class_names and pred_class < len(class_names):
        print(f"Class name: {class_names[pred_class]}")
    print(f"Confidence: {confidence:.4f}")
    
    return pred_class, confidence, all_probs

def batch_inference(model_path, image_folder, class_names=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend([f for f in os.listdir(image_folder) if f.lower().endswith(ext)])
    
    results = []
    for img_file in image_files:
        img_path = os.path.join(image_folder, img_file)
        try:
            image_tensor = preprocess_image(img_path)
            pred_class, confidence, all_probs = predict_single_image(model, image_tensor, device)
            results.append({
                'filename': img_file,
                'predicted_class': pred_class,
                'confidence': confidence,
                'all_probabilities': all_probs
            })
            class_name = class_names[pred_class] if class_names and pred_class < len(class_names) else f"Class {pred_class}"
            print(f"{img_file}: {class_name} ({confidence:.3f})")
        except Exception as e:
            print(f"Error: {img_file}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--image_path")
    parser.add_argument("--image_folder")
    parser.add_argument("--class_names", nargs='+')
    
    args = parser.parse_args()
    
    default_class_names = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4", "Class_5"]
    class_names = args.class_names if args.class_names else default_class_names
    
    if args.image_path:
        inference(args.model_path, args.image_path, class_names)
    elif args.image_folder:
        batch_inference(args.model_path, args.image_folder, class_names)
    else:
        print("Provide --image_path or --image_folder")