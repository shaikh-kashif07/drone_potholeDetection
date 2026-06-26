# ==============================================================================
# --- 1. IMPORT ALL NECESSARY LIBRARIES ---
# ==============================================================================
import cv2
import torch
import timm
import sqlite3
import os
import datetime
import random
import numpy as np
from ultralytics import YOLO
import supervision as sv

# ==============================================================================
# --- 2. CONFIGURATION & MODEL LOADING ---
# ==============================================================================

# --- Path and Database ---
DB_FILE = "pothole_log.db"
SNAPSHOT_DIR = "detection_logs"

# --- Model Loading ---
print("Loading models... This may take a moment.")
# Set device (use GPU if available, otherwise CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Load Pothole Detection Model (YOLOv8)
pothole_model = YOLO("best.pt")
pothole_model.to(DEVICE)
print("YOLOv8 pothole model loaded.")

# Load Depth Estimation Model (MiDaS)
midas_model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas_model.to(DEVICE)
midas_model.eval() # Set model to evaluation mode

# Load MiDaS transformation to prepare images
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform
print("MiDaS depth model loaded.")

# --- Other Configurations ---
WEBCAM_SOURCE = 0  # 0 is usually the built-in webcam
CONFIDENCE_THRESHOLD = 0.6  # Only detect potholes with > 60% confidence
logged_ids = set() # This is our "memory" to stop duplicate logs

# --- Supervision Annotators (for drawing on the video) ---
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# ==============================================================================
# --- 3. HELPER FUNCTIONS (The "Awestruck" Features) ---
# ==============================================================================

def get_simulated_gps():
    """Simulates getting GPS data from a drone. Using Pune, India as base."""
    # Base coordinates for Pune
    base_lat = 18.5204
    base_lon = 73.8567
    # Add a small random offset to simulate movement
    lat = base_lat + random.uniform(-0.001, 0.001)
    lon = base_lon + random.uniform(-0.001, 0.001)
    return lat, lon

def get_severity(pixel_area):
    """Classifies pothole severity based on its pixel area."""
    # These thresholds are for a webcam. You will need to TUNE these
    # for your drone footage based on its altitude!
    if pixel_area > 30000:  # Very large on screen
        return "HIGH"
    elif pixel_area > 10000: # Medium on screen
        return "MEDIUM"
    else:
        return "LOW"

def get_depth_score(frame_crop, midas_transform, midas_model):
    """Estimates a relative depth score for the pothole."""
    try:
        # Prepare the cropped image for the MiDaS model
        img = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)
        input_batch = midas_transform(img).to(DEVICE)

        with torch.no_grad():
            # Run the MiDaS model
            prediction = midas_model(input_batch)
            
            # Resize prediction to match input and convert to numpy
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy()
        
        # Calculate the depth score (we use the median value for robustness)
        depth_score = np.median(depth_map)
        
        # Normalize the score for easier reading
        # We invert it because MiDaS outputs *inverse* depth (larger value = closer)
        normalized_score = 1 - (depth_score / (np.max(depth_map) + 1e-6))
        
        return round(normalized_score, 2) # Return a score like 0.75
        
    except Exception as e:
        print(f"Error in depth estimation: {e}")
        return 0.0 # Return a default score on failure

def log_to_db(lat, lon, severity, depth_score, image_path):
    """Saves a new, unique pothole detection to the SQLite database."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        
        query = """
        INSERT INTO detections (latitude, longitude, severity, estimated_depth_cm, image_path)
        VALUES (?, ?, ?, ?, ?)
        """
        # Note: We are storing the 'depth_score' in the 'estimated_depth_cm' column
        cursor.execute(query, (lat, lon, severity, depth_score, image_path))
        conn.commit()
    except sqlite3.Error as e:
        print(f"Database logging error: {e}")
    finally:
        if conn:
            conn.close()

# ==============================================================================
# --- 4. MAIN REAL-TIME DETECTION LOOP ---
# ==============================================================================

def main():
    # Open the webcam
    cap = cv2.VideoCapture(WEBCAM_SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open webcam source {WEBCAM_SOURCE}")
        return

    print("Starting real-time detection... Press 'q' to quit.")

    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break
        
        # --- Run Pothole Detection & Tracking ---
        results = pothole_model.track(frame, persist=True, conf=CONFIDENCE_THRESHOLD, verbose=False)
        
        # Get detections from Supervision
        detections = sv.Detections.from_ultralytics(results[0])
        
        # This is the magic: get tracker IDs
        if results[0].boxes.id is not None:
            detections.tracker_id = results[0].boxes.id.cpu().numpy().astype(int)
        else:
            # If no tracks yet, just use an empty array
            detections.tracker_id = np.array([])
        
        # Prepare labels for drawing
        labels = []

        # --- Safety Check (CORRECTLY INDENTED) ---
        # Handle frames where detections exist but tracker IDs haven't been assigned yet.
        if len(detections) > 0 and (detections.tracker_id is None or len(detections.tracker_id) != len(detections)):
            # We can't log or label, so just show the raw frame and continue
            cv2.imshow("Pothole Smart Logger - Press 'q' to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue # Skip to the next frame
        # --- End of Safety Check ---

        # --- Process Each Detection (CORRECTLY INDENTED) ---
        for i in range(len(detections)):
            # Get the data for this one detection
            xyxy = detections.xyxy[i]
            confidence = detections.confidence[i]
            tracker_id = detections.tracker_id[i]

            # --- THIS IS THE CORE "NEW LOGIC" ---
            if tracker_id not in logged_ids:
                # --- 1. Mark it as logged ---
                logged_ids.add(tracker_id)
                print(f"--- LOGGED NEW POTHOLE ---")
                print(f"Tracker ID: {tracker_id}")

                # --- 2. Crop the Pothole ---
                pothole_crop = frame[int(xyxy[1]):int(xyxy[3]), int(xyxy[0]):int(xyxy[2])]
                
                # --- 3. Save Snapshot Image ---
                snapshot_filename = f"pothole_id_{tracker_id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                snapshot_path = os.path.join(SNAPSHOT_DIR, snapshot_filename)
                
                # Check if crop is valid before saving
                if pothole_crop.size > 0:
                    cv2.imwrite(snapshot_path, pothole_crop)
                    print(f"Saved snapshot: {snapshot_path}")
                else:
                    snapshot_path = "N/A (Crop Failed)" # Handle edge case
                    print("Warning: Snapshot crop failed.")


                # --- 4. Run "Awestruck" Features ---
                pixel_area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                severity = get_severity(pixel_area)
                
                depth_score = 0.0
                if pothole_crop.size > 0:
                    depth_score = get_depth_score(pothole_crop, transform, midas_model)
                
                lat, lon = get_simulated_gps()
                
                print(f"Severity: {severity}, Depth Score: {depth_score}, GPS: ({lat:.4f}, {lon:.4f})")
                
                # --- 5. Log to Database ---
                log_to_db(lat, lon, severity, depth_score, snapshot_path)
            
            # --- Prepare label for this frame ---
            labels.append(f"ID: {tracker_id} | CONF: {confidence:.2f}")

        # --- Annotate and Display the Frame (CORRECTLY INDENTED) ---
        annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        
        cv2.imshow("Pothole Smart Logger - Press 'q' to quit", annotated_frame)

        # --- Exit loop if 'q' is pressed (CORRECTLY INDENTED) ---
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- Cleanup ---
    print("Shutting down...")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()