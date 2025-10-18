import cv2
import numpy as np

def detect(frame, detect_count, no_detect_count, threshold=10):
    phone_detected = False
    status_text = "No Phone Detected"

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_color = np.array([0, 0, 200])
    upper_color = np.array([180, 255, 255])

    mask = cv2.inRange(hsv, lower_color, upper_color)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        epsilon = 0.04 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(contour)

            if w > 120 and h > 120:  # Increased size threshold to avoid noise
                phone_detected = True
                cv2.drawContours(frame, [approx], -1, (0, 255, 0), 3)
                break

    # Smoothly update counters to avoid flicker
    if phone_detected:
        detect_count = min(detect_count + 1, threshold)
        no_detect_count = max(no_detect_count - 1, 0)
    else:
        no_detect_count = min(no_detect_count + 1, threshold)
        detect_count = max(detect_count - 1, 0)

    # Determine stable status based on counters at threshold
    if detect_count == threshold:
        status_text = "Phone Detected"
    elif no_detect_count == threshold:
        status_text = "No Phone Detected"
    else:
        # Keep previous stable state to avoid flicker;
        # optionally pass in previous status_text or track it externally if needed
        # Here, for simplicity:
        status_text = "Phone Detected" if detect_count > no_detect_count else "No Phone Detected"

    return frame, status_text, detect_count, no_detect_count
