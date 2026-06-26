# ==============================================================================
# --- 1. IMPORT ALL NECESSARY LIBRARIES ---
# ==============================================================================
import streamlit as st
from streamlit_folium import st_folium
import folium
from folium.plugins import HeatMap
import cv2
import torch
import sqlite3
import os
import datetime
import random
import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv
import time
import haversine as hs
import requests 

# ==============================================================================
# --- 2. PAGE CONFIGURATION & MODEL LOADING ---
# ==============================================================================

st.set_page_config(layout="wide", page_title="Pothole Surveillance Dashboard")

if 'logged_ids' not in st.session_state:
    st.session_state.logged_ids = set()

DB_FILE = "pothole_log.db"
SNAPSHOT_DIR = "detection_logs"
TEMP_DIR = "temp" 

if not os.path.exists(TEMP_DIR): os.makedirs(TEMP_DIR)
if not os.path.exists(SNAPSHOT_DIR): os.makedirs(SNAPSHOT_DIR)

CAM_FOCAL_LENGTH_MM = 24
CAM_SENSOR_WIDTH_MM = 6.17
IMAGE_WIDTH_PIXELS = 1280 

@st.cache_resource
def load_models():
    print("Loading AI Models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    pothole_model = YOLO("best.pt")
    pothole_model.to(device)
    
    midas_model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    midas_model.to(device)
    midas_model.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = midas_transforms.small_transform
    
    return pothole_model, midas_model, transform, device

pothole_model, midas_model, transform, DEVICE = load_models()

WEBCAM_SOURCE = 0 
CONFIDENCE_THRESHOLD = 0.6
DUPLICATE_THRESHOLD_METERS = 5 

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# ==============================================================================
# --- 3. HELPER & DATABASE FUNCTIONS ---
# ==============================================================================

def fetch_live_gps(source_option, source_path, fallback_lat, fallback_lon):
    if source_option == "Live URL (RTSP/IP Cam)" and isinstance(source_path, str) and "http" in source_path:
        try:
            sensor_url = source_path.replace('/video', '/sensors.json')
            r = requests.get(sensor_url, timeout=1.0)
            if r.status_code == 200:
                data = r.json()
                if 'gps' in data and 'data' in data['gps'] and len(data['gps']['data']) > 0:
                    latest = data['gps']['data'][-1][1]
                    return latest[0], latest[1]
        except Exception:
            pass 
    return fallback_lat, fallback_lon

def get_real_area(pixel_width, pixel_height, altitude_m):
    if altitude_m <= 0: return 0.0 
    try:
        gsd_cm_per_px = ((altitude_m * 100) * CAM_SENSOR_WIDTH_MM) / (CAM_FOCAL_LENGTH_MM * IMAGE_WIDTH_PIXELS)
        real_width_cm = pixel_width * gsd_cm_per_px
        real_height_cm = pixel_height * gsd_cm_per_px
        area_sq_m = (real_width_cm / 100) * (real_height_cm / 100)
        return round(area_sq_m, 2)
    except Exception:
        return 0.0

def get_depth_score(frame_crop, midas_transform, midas_model):
    try:
        img = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)
        input_batch = midas_transform(img).to(DEVICE)
        with torch.no_grad():
            prediction = midas_model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=img.shape[:2], mode="bicubic", align_corners=False
            ).squeeze()
        depth_map = prediction.cpu().numpy()
        depth_score = np.median(depth_map)
        normalized_score = 1 - (depth_score / (np.max(depth_map) + 1e-6))
        return round(normalized_score, 2)
    except Exception:
        return 0.0

def log_to_db(lat, lon, area_sq_m, depth_score, image_path):
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        query = "INSERT INTO detections (latitude, longitude, estimated_area_sq_m, estimated_depth_score, image_path, status) VALUES (?, ?, ?, ?, ?, ?)"
        cursor.execute(query, (lat, lon, area_sq_m, depth_score, image_path, 'unverified'))
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        if conn: conn.close()

def get_pothole_data():
    try:
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query("SELECT * FROM detections", conn)
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        if conn: conn.close()

def is_new_pothole(new_lat, new_lon, existing_df, threshold_m):
    if existing_df.empty: return True 
    new_point = (new_lat, new_lon)
    for _, row in existing_df.iterrows():
        existing_point = (row['latitude'], row['longitude'])
        distance = hs.haversine(new_point, existing_point, unit=hs.Unit.METERS)
        if distance < threshold_m: return False 
    return True 

def calculate_psi(area, depth):
    area_norm = min(area / 5.0, 1.0) 
    location_factor = 0.5 
    psi = (0.45 * area_norm) + (0.40 * depth) + (0.15 * location_factor)
    return round(psi, 2)

def get_psi_category(psi):
    if psi >= 0.75: return "🔴 CRITICAL"
    elif psi >= 0.45: return "🟡 MEDIUM"
    else: return "🟢 LOW"

# ==============================================================================
# --- 4. STREAMLIT DASHBOARD LAYOUT ---
# ==============================================================================

st.title("🛰️ Real-Time Pothole Surveillance Dashboard")
st.caption("Main Command & Control Panel | Edge Processing Unit")

col_live, col_data = st.columns([0.6, 0.4])

with col_live:
    st.header("C&C Live Feed")
    source_option = st.selectbox("Select Video Source", ["Webcam", "Live URL (RTSP/IP Cam)", "Upload a Video File"])
    source_path = None
    
    if source_option == "Webcam":
        source_path = WEBCAM_SOURCE
    elif source_option == "Live URL (RTSP/IP Cam)":
        source_path = st.text_input("Paste Live Stream URL (e.g., http://192.168.1.15:8080/video)", key="url_input")
    else: 
        uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"], key="file_uploader")
        if uploaded_file is not None:
            temp_file_path = os.path.join(TEMP_DIR, uploaded_file.name)
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            source_path = temp_file_path

    st.markdown("### Mission Coordinates")
    col_lat, col_lon = st.columns(2)
    user_lat = col_lat.text_input("Base Latitude", "18.6244") 
    user_lon = col_lon.text_input("Base Longitude", "73.8210") 
    
    try:
        base_lat_lon = [float(user_lat), float(user_lon)]
    except ValueError:
        base_lat_lon = [18.6244, 73.8210]

    altitude_m = st.slider("Simulated Drone Altitude (meters)", min_value=5, max_value=50, value=15)
    run_feed = st.button("Start Processing", key="start_button", type="primary")
    frame_placeholder = st.empty()
    
with col_data:
    st.header("Mission Data & Analytics")
    
    pothole_df = get_pothole_data()
    total_count = len(pothole_df)
    unverified_count = len(pothole_df[pothole_df['status'] == 'unverified']) if not pothole_df.empty else 0
    
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    metric_total = stat_col1.metric("Total Potholes Logged", f"{total_count}")
    metric_unverified = stat_col2.metric("Unverified Cues", f"{unverified_count}")
    metric_altitude = stat_col3.metric("Altitude (GSD)", f"{altitude_m} m")

    st.subheader("Live Operations Map")
    map_placeholder = st.empty()
    
    m = folium.Map(location=base_lat_lon, zoom_start=15)
    if not pothole_df.empty:
        heat_data = pothole_df[['latitude', 'longitude']].values.tolist()
        HeatMap(heat_data, radius=12).add_to(m)

    with map_placeholder.container():
        st_folium(m, key="main_map", width=700, height=350, returned_objects=[])

# ==============================================================================
# --- 5. MAIN DETECTION LOOP ---
# ==============================================================================

if run_feed and (source_path is not None and source_path != ""):
    cap = cv2.VideoCapture(source_path)
    if source_option == "Live URL (RTSP/IP Cam)":
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
        
    st.session_state.logged_ids = set()
    pothole_df = get_pothole_data() 

    last_gps_fetch_time = 0
    current_gps_lat, current_gps_lon = base_lat_lon[0], base_lat_lon[1]
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.success("Mission Complete. Compiling post-mission analytics below...")
            break
            
        frame_count += 1
        if source_option == "Live URL (RTSP/IP Cam)" and frame_count % 2 != 0:
            continue
            
        # --- THE FLIGHT-SPEED VECTOR FIX ---
        # Simulates linear drone movement to bypass Haversine deadlock in static videos
        if source_option == "Upload a Video File":
            current_gps_lat += 0.000010 
            current_gps_lon += 0.000005
        
        frame = cv2.resize(frame, (IMAGE_WIDTH_PIXELS, int(IMAGE_WIDTH_PIXELS * frame.shape[0] / frame.shape[1])))

        results = pothole_model.track(frame, persist=True, conf=CONFIDENCE_THRESHOLD, verbose=False)
        detections = sv.Detections.from_ultralytics(results[0])
        
        if results[0].boxes.id is not None:
            detections.tracker_id = results[0].boxes.id.cpu().numpy().astype(int)
        else:
            detections.tracker_id = None 
        
        labels = []
        new_detections = False 

        if len(detections) > 0 and (detections.tracker_id is None or len(detections.tracker_id) != len(detections)):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            continue 

        for i in range(len(detections)):
            xyxy = detections.xyxy[i]
            tracker_id = detections.tracker_id[i] if detections.tracker_id is not None else None
            
            if tracker_id is None: continue

            pixel_w = xyxy[2] - xyxy[0]
            pixel_h = xyxy[3] - xyxy[1]
            area_sq_m = get_real_area(pixel_w, pixel_h, altitude_m)

            if tracker_id not in st.session_state.logged_ids:
                st.session_state.logged_ids.add(tracker_id) 
                
                if source_option != "Upload a Video File" and (time.time() - last_gps_fetch_time > 2.0):
                    current_gps_lat, current_gps_lon = fetch_live_gps(source_option, source_path, base_lat_lon[0], base_lat_lon[1])
                    last_gps_fetch_time = time.time()

                lat = current_gps_lat + random.uniform(-0.00002, 0.00002)
                lon = current_gps_lon + random.uniform(-0.00002, 0.00002)
                
                if is_new_pothole(lat, lon, pothole_df, DUPLICATE_THRESHOLD_METERS):
                    new_detections = True
                    pothole_crop = frame[int(xyxy[1]):int(xyxy[3]), int(xyxy[0]):int(xyxy[2])]
                    snapshot_path = "N/A"
                    if pothole_crop.size > 0:
                        snapshot_filename = f"pothole_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                        snapshot_path = os.path.join(SNAPSHOT_DIR, snapshot_filename)
                        cv2.imwrite(snapshot_path, pothole_crop)

                    depth_score = 0.0
                    if pothole_crop.size > 0:
                        depth_score = get_depth_score(pothole_crop, transform, midas_model)
                    
                    log_to_db(lat, lon, area_sq_m, depth_score, snapshot_path)
            
            labels.append(f"ID: {tracker_id} | {area_sq_m:.2f} sq.m")

        annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        frame_placeholder.image(annotated_frame_rgb, channels="RGB", use_container_width=True)

        if new_detections:
            pothole_df = get_pothole_data() 
            total_count = len(pothole_df)
            unverified_count = len(pothole_df[pothole_df['status'] == 'unverified'])
            
            metric_total.metric("Total Potholes Logged", f"{total_count}")
            metric_unverified.metric("Unverified Cues", f"{unverified_count}")
            
            m = folium.Map(location=[current_gps_lat, current_gps_lon], zoom_start=15)
            if not pothole_df.empty:
                heat_data = pothole_df[['latitude', 'longitude']].values.tolist()
                HeatMap(heat_data, radius=12).add_to(m)
            with map_placeholder.container():
                st_folium(m, key=f"map_update_{time.time()}", width=700, height=350, returned_objects=[])

    cap.release()

# ==============================================================================
# --- 6. POST-MISSION ANALYTICS & EXPORT ---
# ==============================================================================
st.divider()
st.header("📊 Post-Mission Analytical Report")

final_df = get_pothole_data()

if not final_df.empty:
    # Compute dynamic columns safely without altering the database schema
    final_df['PSI'] = final_df.apply(lambda row: calculate_psi(row['estimated_area_sq_m'], row['estimated_depth_score']), axis=1)
    final_df['Priority'] = final_df['PSI'].apply(get_psi_category)
    
    # Create the Live Dashboard Charts
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.subheader("Severity Distribution")
        severity_counts = final_df['Priority'].value_counts()
        st.bar_chart(severity_counts, color="#ff4b4b")
        
    with col_c2:
        st.subheader("Area vs. Depth Spread")
        st.scatter_chart(data=final_df, x='estimated_area_sq_m', y='estimated_depth_score', color="#0068c9")
        
    # Render the Matrix Table
    st.subheader("Anomaly Ledger")
    display_cols = ['id', 'timestamp', 'latitude', 'longitude', 'estimated_area_sq_m', 'estimated_depth_score', 'PSI', 'Priority', 'status']
    st.dataframe(final_df[display_cols], use_container_width=True, hide_index=True)

    # Automated Export Core
    csv_data = final_df[display_cols].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Engineering Report (CSV)",
        data=csv_data,
        file_name=f"Pothole_Mission_Report_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        type="primary"
    )
else:
    st.info("No data logged yet. Start a mission to generate analytics.")