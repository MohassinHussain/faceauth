import streamlit as st
import cv2
import numpy as np
import os
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

from face_detection.blazeface import detect_face
from face_embedding.inference import get_embedding
from liveness_detection.inference import check_liveness
from utils.similarity import cosine_similarity
from config import *

# Set page config for a premium look
st.set_page_config(
    page_title="SecureFace Auth",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a more polished look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .status-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
        font-weight: bold;
    }
    .auth-success {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .auth-denied {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .spoof-detected {
        background-color: #fff3cd;
        color: #856404;
        border: 1px solid #ffeeba;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ SecureFace Authentication System")

# Initialize session state
if "stored_embedding" not in st.session_state:
    if os.path.exists(EMBEDDING_DB):
        try:
            st.session_state.stored_embedding = np.load(EMBEDDING_DB)
        except:
            st.session_state.stored_embedding = None
    else:
        st.session_state.stored_embedding = None

if "last_status" not in st.session_state:
    st.session_state.last_status = {"msg": "Ready", "type": "info"}

sidebar = st.sidebar
st.sidebar.image("https://www.gstatic.com/lamda/images/favicon_v2_f8546a9a065.png", width=50) # Placeholder for logo
mode = sidebar.radio("Navigation", ["Home", "1. Register Face", "2. Authenticate"])

class FaceProcessor(VideoProcessorBase):
    def __init__(self):
        self.last_frame = None

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.last_frame = img.copy()
        return av.VideoFrame.from_ndarray(img, format="bgr24")

if mode == "Home":
    st.markdown("""
    ### Welcome to SecureFace
    This system uses a multi-layered approach for secure identity verification:
    1. **Haar Cascade**: Efficient face detection.
    2. **MobileNetV3 (ArcFace)**: High-accuracy face embeddings.
    3. **MobileNetV2 (Liveness)**: Passive liveness detection to prevent spoofing.
    
    **Instructions:**
    - Navigate to **Register Face** to enroll your biometric data.
    - Use **Authenticate** to verify your identity.
    """)
    if st.session_state.stored_embedding is not None:
        st.success("✅ A user is already registered in this system.")
    else:
        st.warning("⚠️ No user registered. Please go to the Register section.")

elif mode == "1. Register Face":
    st.header("👤 Face Registration")
    st.info("Look directly into the camera and click 'Register My Biometrics'.")
    
    ctx = webrtc_streamer(
        key="registration",
        video_processor_factory=FaceProcessor,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
    )

    if st.button("Register My Biometrics"):
        if ctx.video_processor and ctx.video_processor.last_frame is not None:
            frame = ctx.video_processor.last_frame
            face = detect_face(frame)
            
            if face is not None:
                with st.spinner("Processing biometric data..."):
                    live_score = check_liveness(face)
                    if live_score > LIVENESS_THRESHOLD:
                        embedding = get_embedding(face)
                        np.save(EMBEDDING_DB, embedding)
                        st.session_state.stored_embedding = embedding
                        st.balloons()
                        st.success(f"✅ Registration Successful! (Liveness: {live_score:.2f})")
                    else:
                        st.error(f"❌ Spoof Detected! Registration Rejected. (Liveness Score: {live_score:.2f})")
            else:
                st.warning("⚠️ Face not detected. Please adjust your position.")
        else:
            st.error("Please start the camera stream first.")

elif mode == "2. Authenticate":
    st.header("🔑 Biometric Authentication")
    
    if st.session_state.stored_embedding is None:
        st.error("Operation Denied: No user registered. Please register first.")
    else:
        ctx = webrtc_streamer(
            key="authentication",
            video_processor_factory=FaceProcessor,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": True, "audio": False},
        )

        col1, col2 = st.columns([2, 1])
        
        with col2:
            st.subheader("Scan Results")
            if st.button("Start Scan"):
                if ctx.video_processor and ctx.video_processor.last_frame is not None:
                    frame = ctx.video_processor.last_frame
                    face = detect_face(frame)
                    
                    if face is not None:
                        with st.spinner("Verifying..."):
                            live_score = check_liveness(face)
                            emb = get_embedding(face)
                            similarity = cosine_similarity(st.session_state.stored_embedding, emb)
                            
                            is_live = live_score > LIVENESS_THRESHOLD
                            is_match = similarity > COSINE_THRESHOLD
                            
                            if is_live and is_match:
                                st.markdown('<div class="status-box auth-success">✅ AUTHENTICATED<br>Access Granted</div>', unsafe_allow_html=True)
                                st.info(f"Identity Match: {similarity:.2f} | Liveness: {live_score:.2f}")
                                st.balloons()
                            elif not is_live:
                                st.markdown('<div class="status-box spoof-detected">❌ SPOOF DETECTED<br>Real Human Not Detected</div>', unsafe_allow_html=True)
                                st.warning(f"Liveness Score: {live_score:.2f} (Threshold: {LIVENESS_THRESHOLD})")
                            else:
                                st.markdown('<div class="status-box auth-denied">❌ ACCESS DENIED<br>Identity Mismatch</div>', unsafe_allow_html=True)
                                st.error(f"Match Score: {similarity:.2f} (Required: {COSINE_THRESHOLD})")
                    else:
                        st.warning("⚠️ Face not detected during scan.")
                else:
                    st.error("Please start the camera stream first.")

st.markdown("---")
st.sidebar.markdown(f"""
**System Settings**
- Liveness Threshold: `{LIVENESS_THRESHOLD}`
- Match Threshold: `{COSINE_THRESHOLD}`
""")
