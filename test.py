import cv2
import numpy as np
import math
import tensorflow as tf


MODEL_PATH  = r"C:\Users\User\OneDrive\Desktop\fyp\Model\keras_model.h5"
LABELS_PATH = r"C:\Users\User\OneDrive\Desktop\fyp\Model\labels.txt"

IMG_SIZE           = 224
OFFSET             = 20
MOVE_THRESHOLD     = 30
STABLE_FRAMES_NEEDED = 10


print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

with open(LABELS_PATH, 'r') as f:
    labels = [line.strip() for line in f.readlines() if line.strip()]

print("Labels loaded:", labels)


label_display = {
    "aircondoff":  ("Aircon OFF",    (100, 100, 200)),
    "aircondon":   ("Aircon ON",     (255, 180,   0)),
    "alllampoff":  ("All Lamps OFF", ( 50,  50,  50)),
    "alllampon":   ("All Lamps ON",  (  0, 255, 180)),
    "doorclosed":  ("Door Closed",   ( 60,  60, 200)),
    "dooropened":  ("Door Open",     (200, 160,   0)),
    "lamp1off":    ("Lamp 1 OFF",    ( 80,  80,  80)),
    "lamp1on":     ("Lamp 1 ON",     (  0, 220, 255)),
    "lamp2off":    ("Lamp 2 OFF",    (100,  60,  60)),
    "lamp2on":     ("Lamp 2 ON",     (  0, 180, 255)),
}


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Trying camera index 1...")
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: No camera found!")
        exit()


from cvzone.HandTrackingModule import HandDetector
detector = HandDetector(maxHands=1)


def preprocess(img_bgr, x, y, w, h, offset, img_size):
    """
    Crop the hand region, pad to square with a WHITE background,
    resize to img_size × img_size, then normalise to [0, 1].

    This mirrors exactly what was done when the training images
    were collected (white‑canvas + aspect‑ratio padding).
    If your training images were collected differently, adjust here.
    """
    
    H_frame, W_frame = img_bgr.shape[:2]
    x1 = max(0, x - offset)
    y1 = max(0, y - offset)
    x2 = min(W_frame, x + w + offset)
    y2 = min(H_frame, y + h + offset)

    imgCrop = img_bgr[y1:y2, x1:x2]
    if imgCrop.size == 0:
        return None

    imgWhite = np.ones((img_size, img_size, 3), np.uint8) * 255

    crop_h, crop_w = imgCrop.shape[:2]
    aspect = crop_h / crop_w

    if aspect > 1:                          
        k    = img_size / crop_h
        wCal = math.ceil(k * crop_w)
        if wCal <= 0:
            return None
        imgResize = cv2.resize(imgCrop, (wCal, img_size))
        wGap = math.ceil((img_size - wCal) / 2)
        imgWhite[:, wGap:wGap + wCal] = imgResize
    else:                                   
        k    = img_size / crop_w
        hCal = math.ceil(k * crop_h)
        if hCal <= 0:
            return None
        imgResize = cv2.resize(imgCrop, (img_size, hCal))
        hGap = math.ceil((img_size - hCal) / 2)
        imgWhite[hGap:hGap + hCal, :] = imgResize

    
    img_float = imgWhite.astype(np.float32) / 255.0

    # Add batch dimension → (1, 224, 224, 3)
    return np.expand_dims(img_float, axis=0)


def predict(img_input):
    """Run inference and return (label_key, confidence)."""
    preds = model.predict(img_input, verbose=0)[0]   
    index = int(np.argmax(preds))
    confidence = float(preds[index])
    return labels[index], confidence                 


def bbox_moved(b1, b2, threshold):
    return abs(b1[0] - b2[0]) > threshold or abs(b1[1] - b2[1]) > threshold



last_bbox      = None
current_label  = None
current_color  = (100, 100, 100)
stable_counter = 0


while True:
    success, img = cap.read()
    if not success or img is None:
        print("Error: Cannot read frame.")
        break

    imgOutput   = img.copy()
    hands, img  = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h   = hand['bbox']
        current_bbox  = (x, y, w, h)

       
        if last_bbox is not None and bbox_moved(last_bbox, current_bbox, MOVE_THRESHOLD):
            stable_counter = 0
            current_label  = None
        else:
            stable_counter += 1

        last_bbox = current_bbox

        
        if stable_counter == STABLE_FRAMES_NEEDED:
            img_input = preprocess(img, x, y, w, h, OFFSET, IMG_SIZE)

            if img_input is not None:
                detected, confidence = predict(img_input)

                if detected in label_display:
                    current_label, current_color = label_display[detected]
                else:
                    current_label  = detected       
                    current_color  = (200, 200, 0)

                print(f"Detected: {current_label}  ({confidence*100:.1f}%)")

        
        box_color = current_color if current_label else (180, 180, 180)
        cv2.rectangle(imgOutput,
                      (x - OFFSET, y - OFFSET),
                      (x + w + OFFSET, y + h + OFFSET),
                      box_color, 3)

       
        if current_label:
            text_x = x - OFFSET
            text_y = y - OFFSET - 10
            (text_w, text_h), _ = cv2.getTextSize(
                current_label, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)
            cv2.rectangle(imgOutput,
                          (text_x, text_y - text_h - 12),
                          (text_x + text_w + 16, text_y + 4),
                          current_color, cv2.FILLED)
            cv2.putText(imgOutput, current_label,
                        (text_x + 8, text_y - 4),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)

        
        elif stable_counter < STABLE_FRAMES_NEEDED:
            progress = int((stable_counter / STABLE_FRAMES_NEEDED) * 100)
            hint = f"Hold still... {progress}%"
            cv2.putText(imgOutput, hint,
                        (x - OFFSET, y - OFFSET - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    else:
       
        last_bbox      = None
        stable_counter = 0
        current_label  = None
        current_color  = (100, 100, 100)

        h_frame, w_frame = imgOutput.shape[:2]
        cv2.rectangle(imgOutput,
                      (0, h_frame - 40), (w_frame, h_frame),
                      (30, 30, 30), cv2.FILLED)
        cv2.putText(imgOutput, "No hand detected",
                    (10, h_frame - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 1)

    cv2.imshow("Hand Gesture Recognition", imgOutput)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()