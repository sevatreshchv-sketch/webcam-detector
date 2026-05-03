import cv2
import time

# =========================
# LOAD FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# =========================
# START WEBCAM
# =========================
cap = cv2.VideoCapture(0)

prev_frame = None
recording = False
out = None

# FPS calculation
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    fps = int(1 / (current_time - prev_time + 1e-6))
    prev_time = current_time

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # =========================
    # MOTION DETECTION
    # =========================
    motion_detected = False

    if prev_frame is not None:
        diff = cv2.absdiff(prev_frame, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        motion = thresh.sum()

        if motion > 500000:
            motion_detected = True

    prev_frame = gray

    # =========================
    # COLOR + STATUS
    # =========================
    if motion_detected:
        color = (0, 0, 255)
        cv2.putText(frame, "Motion detected!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    color,
                    2)

        # START RECORDING
        if not recording:
            filename = f"recording_{int(time.time())}.avi"
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(filename, fourcc, 20.0,
                                  (frame.shape[1], frame.shape[0]))
            recording = True

    else:
        color = (0, 255, 0)

        # STOP RECORDING
        if recording:
            recording = False
            out.release()

    # =========================
    # FACE DETECTION
    # =========================
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f'Person {i+1}',
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2)

    # =========================
    # PEOPLE COUNT
    # =========================
    cv2.putText(frame, f'People: {len(faces)}',
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2)

    # =========================
    # FPS DISPLAY
    # =========================
    cv2.putText(frame, f'FPS: {fps}',
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2)

    # =========================
    # RECORDING STATUS
    # =========================
    if recording:
        cv2.putText(frame, "RECORDING",
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

        out.write(frame)

    # =========================
    # DISPLAY
    # =========================
    cv2.imshow("Webcam AI System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
