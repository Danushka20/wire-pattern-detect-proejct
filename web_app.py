import os
import cv2
import numpy as np
import json
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
from detector import WireAnalysis
from augmentor import DataAugmentor
from trainer import Trainer
from camera import VideoCamera
import threading
import torch

app = Flask(__name__)
detector = WireAnalysis()
augmentor = DataAugmentor()
trainer = Trainer()

# Folders for dataset
UPLOAD_FOLDER = 'dataset/images'
MASK_FOLDER = 'dataset/masks'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MASK_FOLDER, exist_ok=True)

@app.route('/')
def index():
    # List uploaded images
    images = os.listdir(UPLOAD_FOLDER)
    return render_template('index.html', images=images)

@app.route('/upload', methods=['POST'])
def upload():
    files = request.files.getlist('image')
    uploaded_count = 0
    
    for file in files:
        if file and file.filename:
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            
            # Auto-process immediately upon upload
            img = cv2.imread(filepath)
            if img is not None:
                result, _ = detector.analyze(img)
                
                # Save the mask automatically
                mask_path = os.path.join(MASK_FOLDER, filename.replace('.jpg', '.png').replace('.jpeg', '.png'))
                cv2.imwrite(mask_path, result['mask'])
                uploaded_count += 1
            
    # Redirect to home to see the gallery of uploaded items
    return redirect(url_for('index'))

@app.route('/view/<filename>')
def view_result(filename):
    return render_template('view.html', filename=filename)

@app.route('/image/<path:filename>')
def serve_image(filename):
    from flask import send_from_directory
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/mask/<path:filename>')
def serve_mask(filename):
    from flask import send_from_directory
    mask_name = filename.replace('.jpg', '.png').replace('.jpeg', '.png')
    return send_from_directory(MASK_FOLDER, mask_name)

@app.route('/augment/<filename>', methods=['POST'])
def augment_data(filename):
    # Load original
    img_path = os.path.join(UPLOAD_FOLDER, filename)
    mask_name = filename.replace('.jpg','.png').replace('.jpeg','.png')
    mask_path = os.path.join(MASK_FOLDER, mask_name)
    
    if not os.path.exists(img_path) or not os.path.exists(mask_path):
        return "Error: Original data not found", 404
        
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None or mask is None:
        return "Error: Could not read image or mask", 500

    # Generate 20 variations
    results = augmentor.generate_versions(img, mask, count=20)
    
    # Save results
    base_name = os.path.splitext(filename)[0]
    for res in results:
        new_name_base = f"{base_name}_{res['suffix']}"
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, new_name_base + ".jpg"), res['image'])
        cv2.imwrite(os.path.join(MASK_FOLDER, new_name_base + ".png"), res['mask'])
        
    return redirect(url_for('index'))

@app.route('/train', methods=['POST'])
def train_model():
    # Run in a separate thread to not block the UI
    def run_training():
        result = trainer.train(UPLOAD_FOLDER, MASK_FOLDER)
        print("Training completed:", result)

    thread = threading.Thread(target=run_training)
    thread.start()
    
    return render_template('training.html')

def gen_frames():
    camera = VideoCamera()
    
    # We check trainer status directly inside loop or once inside function
    # But since training can finish while we are watching, checking in loop is better
    # However, to avoid spamming prints, we can just check silently.

    while True:
        frame = camera.get_frame()
        if frame is None:
            break
            
        # Processing Logic
        # Try to use AI model if ready
        mask = None
        if trainer.is_ready:
             mask = trainer.predict(frame)
        
        if mask is not None:
            # Post-processing: Remove AI Noise (Small blobs)
            ai_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            clean_ai_mask = np.zeros_like(mask)
            for c in ai_contours:
                if cv2.contourArea(c) > 100: # Only keep confident wire predictions
                    cv2.drawContours(clean_ai_mask, [c], -1, 255, -1)
            mask = clean_ai_mask

            # Step 4: Use Trained AI
            # Green overlay for AI detection
            # Create green layer
            green_channel = np.zeros_like(frame)
            green_channel[:,:,1] = mask # Set green channel where mask is white
            
            # Blend: Original 0.7 + Green 0.3
            mask_bool = mask > 0
            if np.any(mask_bool):
                blended = cv2.addWeighted(frame[mask_bool], 0.7, green_channel[mask_bool], 0.3, 0)
                frame[mask_bool] = blended
            
            # Draw Bounding Box around AI prediction (Blue)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                # Area filter already done on mask, so just draw
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(frame, f"AI Wire", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            cv2.putText(frame, "Mode: AI Model (Learned)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            # Step 1: Use Structural Detector (Fallback)
            # Either because model not trained or not loaded
            result, debug_img = detector.analyze(frame)
            frame = debug_img
            cv2.putText(frame, "Mode: Structural (Basic)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Encode to JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/live')
def live_camera():
    return render_template('camera.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
