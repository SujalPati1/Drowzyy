from Models import yawn, eye, phone, tilted
from flask import Flask, render_template, Response, jsonify
import cv2

app = Flask(__name__)
camera = cv2.VideoCapture(0)

# Global counters for phone detection persistence
detect_count = 0
no_detect_count = 0

# Global variable for eye status to inform frontend about drowsiness
eye_status_global = "Eyes Open"

def gen_frames():
    global detect_count, no_detect_count, eye_status_global
    while True:
        success, frame = camera.read()
        if not success:
            break
        frame = cv2.flip(frame, 1)

        frame, yawn_status = yawn.detect(frame)
        frame, drowsy_status = eye.detect(frame)
        eye_status_global = drowsy_status  # Update global status for frontend
        frame, head_tilt_status = tilted.detect(frame)
        frame, phone_status, detect_count, no_detect_count = phone.detect(frame, detect_count, no_detect_count)

        status_lines = [
            f"1. Yawn: {yawn_status}",
            f"2. Drowsy: {drowsy_status}",
            f"3. Head Tilt: {head_tilt_status}",
            f"4. Phone: {phone_status}"
        ]

        y_offset = 30
        line_height = 30

        for i, line in enumerate(status_lines):
            color = (0, 0, 255) if "ALERT" in line or "Tilted" in line or "Yawning" in line or "Detected" in line else (0, 255, 0)
            current_y = y_offset + (i * line_height)
            cv2.putText(frame, line, (10, current_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# New endpoint to send current eye status as JSON
@app.route('/status')
def status():
    return jsonify({"eye_status": eye_status_global})

if __name__ == "__main__":
    app.run(debug=True)
