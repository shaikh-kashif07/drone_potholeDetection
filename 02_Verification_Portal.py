import streamlit as st
import sqlite3
import pandas as pd
import os

DB_FILE = "pothole_log.db"

# ==============================================================================
# --- DATABASE & MATH HELPER FUNCTIONS ---
# ==============================================================================

def get_next_unverified_pothole():
    try:
        conn = sqlite3.connect(DB_FILE)
        query = "SELECT * FROM detections WHERE status = 'unverified' LIMIT 1"
        df = pd.read_sql_query(query, conn)
        return df
    except Exception as e:
        st.error(f"Database read error: {e}")
        return pd.DataFrame()
    finally:
        if conn: conn.close()

def update_pothole_status(pothole_id, new_status):
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        query = "UPDATE detections SET status = ? WHERE id = ?"
        cursor.execute(query, (new_status, pothole_id))
        conn.commit()
    except sqlite3.Error as e:
        st.error(f"Database update error: {e}")
    finally:
        if conn: conn.close()

def calculate_psi(area, depth):
    area_norm = min(area / 5.0, 1.0) 
    location_factor = 0.5 
    psi = (0.45 * area_norm) + (0.40 * depth) + (0.15 * location_factor)
    return round(psi, 2)

def get_psi_category(psi):
    if psi >= 0.75: return "🔴 CRITICAL RISK"
    elif psi >= 0.45: return "🟡 MEDIUM RISK"
    else: return "🟢 LOW RISK"

# ==============================================================================
# --- PAGE LAYOUT & LOGIC ---
# ==============================================================================

st.set_page_config(layout="wide", page_title="Verification Portal")

st.title("✅ Human-in-the-Loop (HITL) Verification Portal")
st.caption("Review, validate, and triage AI-detected road anomalies.")

# Force load the next pothole if state is empty
if 'current_pothole' not in st.session_state or st.session_state.current_pothole is None:
    st.session_state.current_pothole = get_next_unverified_pothole()

pothole_to_verify = st.session_state.current_pothole

if pothole_to_verify is None or pothole_to_verify.empty:
    st.success("🎉 All anomalies have been verified! The queue is clear.")
    st.balloons()
    
    if st.button("Refresh Queue"):
        st.session_state.current_pothole = None
        st.rerun()
else:
    pothole = pothole_to_verify.iloc[0]
    pothole_id = pothole['id']
    image_path = pothole['image_path']
    
    # Calculate Live PSI
    psi_score = calculate_psi(pothole['estimated_area_sq_m'], pothole['estimated_depth_score'])
    priority_tag = get_psi_category(psi_score)

    st.subheader(f"Target Acquired | ID: {pothole_id}")
    
    col_img, col_data = st.columns([0.5, 0.5])
    
    with col_img:
        st.markdown("### AI Snapshot Capture")
        if os.path.exists(image_path):
            st.image(image_path, use_container_width=True)
        else:
            st.warning(f"Image artifact not found on disk: {image_path}")

    with col_data:
        st.markdown("### Structural Metrics")
        
        # Displaying data cleanly
        m1, m2 = st.columns(2)
        m1.metric("Estimated Area", f"{pothole['estimated_area_sq_m']} sq.m")
        m2.metric("Relative Depth", f"{pothole['estimated_depth_score']}")
        
        st.metric("Pothole Severity Index (PSI)", f"{psi_score}")
        st.markdown(f"**Triage Status:** {priority_tag}")
        st.caption(f"Logged at: {pothole['timestamp']} | Location: {pothole['latitude']:.4f}, {pothole['longitude']:.4f}")
        
        st.divider()
        st.markdown("### Operator Decision")
        
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        
        if btn_col1.button("✔️ Confirm Damage", use_container_width=True, type="primary"):
            update_pothole_status(pothole_id, "confirmed")
            st.session_state.current_pothole = None 
            st.rerun() 

        if btn_col2.button("❌ Reject (False Positive)", use_container_width=True):
            update_pothole_status(pothole_id, "rejected")
            st.session_state.current_pothole = None 
            st.rerun() 

        if btn_col3.button("⏭️ Skip For Now", use_container_width=True):
            # Temporarily mark as skipped to avoid infinite loops if an operator can't decide
            update_pothole_status(pothole_id, "skipped_review")
            st.session_state.current_pothole = None 
            st.rerun()