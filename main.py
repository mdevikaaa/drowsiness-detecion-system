import cv2
import pygame

# Initialize alarm
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")
pygame.mixer.music.set_volume(1.0)  # Maximum volume

# Load Haar Cascade files
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    "haarcascade_eye.xml"
)

# Open webcam
camera = cv2.VideoCapture(0)

closed_eye_frames = 0
ALARM_THRESHOLD = 10

while True:

    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    eyes_detected = False

    for (x, y, w, h) in faces:

        # Draw face rectangle (Blue)
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        # Face region
        face_gray = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        # Detect eyes only in upper half of face
        upper_face = face_gray[0:h//2, :]

        eyes = eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(25, 25)
        )

        # Draw eye rectangles (Green)
        for (ex, ey, ew, eh) in eyes:

            cv2.rectangle(
                face_color,
                (ex, ey),
                (ex + ew, ey + eh),
                (0, 255, 0),
                2
            )

        # Eyes detected
        if len(eyes) >= 2:
            eyes_detected = True

    # Drowsiness logic
    if eyes_detected:
        closed_eye_frames = 0

        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()

    else:
        closed_eye_frames += 1

    # Alarm trigger
    if closed_eye_frames >= ALARM_THRESHOLD:

        cv2.putText(
            frame,
            "WAKE UP!",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.play(-1)

    cv2.imshow(
        "Drowsiness Detection System",
        frame
    )

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()