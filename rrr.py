import cv2
import pyttsx3
from collections import defaultdict
from ultralytics import YOLO

# Load YOLOv8 model (COCO dataset, 80 classes)
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access webcam.")
    exit()

def speak(text):
    engine = pyttsx3.init(driverName="sapi5")  # fresh engine each time
    engine.setProperty('volume', 1.0)
    engine.setProperty('rate', 175)
    voices = engine.getProperty('voices')
    if voices:
        engine.setProperty('voice', voices[0].id)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

def position_bucket(box, frame_width):
    x1, _, x2, _ = box
    center = (x1 + x2) / 2.0
    if center < frame_width * 0.33:
        return "left"
    elif center > frame_width * 0.66:
        return "right"
    else:
        return "center"

# Grammar fixes for plurals
def pluralize(label: str, count: int) -> str:
    irregulars = {
        "person": "people",
        "man": "men",
        "woman": "women",
        "child": "children",
        "mouse": "mice",
        "goose": "geese",
        "tooth": "teeth",
        "foot": "feet",
        "bus": "buses",
    }
    if count == 1:
        return label
    if label in irregulars:
        return irregulars[label]
    if label.endswith("y") and label[-2] not in "aeiou":
        return label[:-1] + "ies"  # city -> cities
    if label.endswith(("s", "x", "z", "ch", "sh")):
        return label + "es"        # box -> boxes, bus -> buses
    return label + "s"

last_sentence = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    # Store objects grouped by (label, position)
    grouped = defaultdict(int)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if conf > 0.6:
                pos = position_bucket((x1, y1, x2, y2), frame.shape[1])
                grouped[(label, pos)] += 1

    messages = []
    for (label, pos), count in grouped.items():
        if count == 1:
            messages.append(f"{label} on the {pos}")
        else:
            messages.append(f"{count} {pluralize(label, count)} on the {pos}")

    if messages:
        sentence = ", ".join(messages)
        if sentence != last_sentence:  # only speak when scene changes
            print("[SPEAK]", sentence)
            speak(sentence)
            last_sentence = sentence

    cv2.imshow("Object Detection with Voice Feedback", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

