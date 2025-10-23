import cv2
import face_recognition
import numpy as np
import pickle
from datetime import datetime
import firebase_admin
from firebase_admin import credentials, db

# --------- Load Encodings ---------
with open('encodings.pkl', 'rb') as f:
    encoded_faces, student_names = pickle.load(f)

all_students = student_names.copy()   # list of all students
recognized_students = set()           # set to track detected students

# --------- Firebase Setup ---------
cred = credentials.Certificate("firebase_credentials.json")  # Path to your Firebase JSON
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://facerecognitionattendanc-a3324-default-rtdb.firebaseio.com/'  # Replace with your database URL
})

ref = db.reference("Attendance")  # Root node for attendance

# --------- Mark Attendance Function ---------
def mark_attendance(student_name, date, time, period, status='Present'):
    student_ref = ref.child(date).child(period).child(student_name)

    # Avoid duplicate entries
    if student_ref.get() is None:
        student_ref.set({
            'Name': student_name,
            'Date': date,
            'Time': time,
            'Period': period,
            'Status': status
        })

# --------- Get Current Period ---------
current_period = input("Enter current period name : ")

# --------- Start Webcam ---------
cap = cv2.VideoCapture(0)
print("Starting attendance system... Press 'q' to end session.")

# Initialize date and time variables
date_today = ""
time_now = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    # Current date and time
    now = datetime.now()
    date_today = now.strftime('%d-%m-%Y')      # dd-mm-yyyy
    time_now = now.strftime('%I:%M:%S %p')     # 12-hour format with AM/PM

    for encode_face, face_loc in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(encoded_faces, encode_face)
        face_distances = face_recognition.face_distance(encoded_faces, encode_face)
        match_index = np.argmin(face_distances)

        if matches[match_index]:
            student_name = student_names[match_index]
            recognized_students.add(student_name)

            # Draw rectangle and student name
            y1, x2, y2, x1 = face_loc
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, student_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Mark Present
            mark_attendance(student_name, date_today, time_now,
                            period=current_period, status='Present')

    cv2.imshow('Attendance System', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --------- Mark Absentees ---------
for student in all_students:
    if student not in recognized_students:
        mark_attendance(student, date_today, time_now,
                        period=current_period, status='Absent')

print("✅ Attendance session ended. Firebase updated successfully.")
