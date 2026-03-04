import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import Image

# ==============================
# CONFIG
# ==============================
DATA_DIR = "photos"
MODEL_PATH = "human_classifier.pth"
BATCH_SIZE = 32
EPOCHS = 4
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STREAM_URL = "http://192.168.212.5:8000/video"
CONF_THRESHOLD = 0.85
DETECT_EVERY_N_FRAMES = 5  # Only run face detection every 5 frames

# ==============================
# TRANSFORMS
# ==============================
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ==============================
# LOAD DATA
# ==============================
dataset = datasets.ImageFolder(DATA_DIR, transform=transform_train)
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
class_names = dataset.classes
print("Classes:", class_names)

# ==============================
# MODEL
# ==============================
model = models.mobilenet_v2(pretrained=True)
model.classifier[1] = nn.Linear(model.last_channel, 2)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ==============================
# TRAINING
# ==============================
def train():
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Loss: {running_loss/len(train_loader):.4f} "
              f"Accuracy: {100*correct/total:.2f}%")

    torch.save(model.state_dict(), MODEL_PATH)
    print("Model saved!")

# ==============================
# LOAD MODEL
# ==============================
def load_model():
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

# ==============================
# PREDICT CROP
# ==============================
def predict_crop(crop):
    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    image = transform_val(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    return class_names[predicted.item()], confidence.item()

# ==============================
# LIVE FACE DETECTION
# ==============================
def live_face_detection():
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print("Error opening stream")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    frame_count = 0
    detected_faces = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run face detection only every N frames
        if frame_count % DETECT_EVERY_N_FRAMES == 0:
            detected_faces = []
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))

            for (x, y, w, h) in faces:
                crop = frame[y:y+h, x:x+w]
                label, conf = predict_crop(crop)
                if label == "human" and conf >= CONF_THRESHOLD:
                    detected_faces.append((x, y, w, h, conf))

        # Draw bounding boxes for detected faces
        for (x, y, w, h, conf) in detected_faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"HUMAN {conf*100:.1f}%", (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Display human face count
        if detected_faces:
            cv2.putText(frame, f"Faces: {len(detected_faces)}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

        cv2.imshow("Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print("Training model...")
        train()
    print("Loading model...")
    load_model()
    print("Starting live face detection...")
    live_face_detection()
