import face_recognition
import os
import cv2
import pickle

# Path to folder containing student images
dataset_path = r'F:\Face_Recognition_Attendance_System\dataset'
images = []
names = []

print("Loading student images...")

# Load images and names
for file in os.listdir(dataset_path):
    file_path = os.path.join(dataset_path, file)
    img = cv2.imread(file_path)

    if img is None:
        print(f"❌ Could not read {file}, skipping...")
        continue

    images.append(img)
    names.append(os.path.splitext(file)[0])  # filename without extension

print(f"✅ Loaded {len(images)} images.")

# Function to encode faces
def encode_faces(images):
    encode_list = []
    for idx, img in enumerate(images):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(img_rgb)

        if encodings:
            encode_list.append(encodings[0])
            print(f"Encoded {names[idx]}")
        else:
            print(f"⚠️ No face found in {names[idx]}'s image, skipping...")
    return encode_list

# Encode all faces
encoded_faces = encode_faces(images)

# Save encodings and names to pickle file
with open('encodings.pkl', 'wb') as f:
    pickle.dump((encoded_faces, names), f)

print("✅ Face encoding completed and saved as encodings.pkl")
