import threading
import av
import cv2
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

st.set_page_config(page_title="Air-Drawn Digit Recognition", page_icon="✍️", layout="wide")

MODEL_PATH = "trained_model.pkl"
# Lower-resolution frames reduce CPU and memory pressure on cloud hosting.
WIDTH, HEIGHT = 480, 360
BOX_X, BOX_Y, BOX_SIZE = 90, 30, 300
PINCH_THRESHOLD = 0.055

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

class AirDrawingProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = load_model()
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_hands = mp.solutions.hands
        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.previous_point = None
        self.drawing = False
        self.predicted_digit = None
        self.confidence = None
        self.clear_frames = 0
        self.clear_latched = False
        self.lock = threading.Lock()

    @staticmethod
    def finger_up(hand, tip, pip):
        return hand.landmark[tip].y < hand.landmark[pip].y

    def preprocess(self):
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        roi = gray[BOX_Y:BOX_Y + BOX_SIZE, BOX_X:BOX_X + BOX_SIZE]
        _, binary = cv2.threshold(roi, 20, 255, cv2.THRESH_BINARY)
        if cv2.countNonZero(binary) == 0:
            return None
        points = cv2.findNonZero(binary)
        if points is None:
            return None
        x, y, w, h = cv2.boundingRect(points)
        digit = binary[y:y + h, x:x + w]
        size = max(w, h)
        square = np.zeros((size, size), dtype=np.uint8)
        square[(size-h)//2:(size-h)//2+h, (size-w)//2:(size-w)//2+w] = digit
        image_28 = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
        moments = cv2.moments(image_28)
        if moments["m00"] != 0:
            center_x = moments["m10"] / moments["m00"]
            center_y = moments["m01"] / moments["m00"]
            shift_x = int(round(13.5 - center_x))
            shift_y = int(round(13.5 - center_y))
            matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            image_28 = cv2.warpAffine(image_28, matrix, (28, 28))
        return image_28.astype(np.float32).reshape(1, 784) / 255.0

    def predict(self):
        features = self.preprocess()
        if features is None:
            self.predicted_digit, self.confidence = None, None
            return
        self.predicted_digit = self.model.predict(features)[0]
        if hasattr(self.model, "predict_proba"):
            self.confidence = float(np.max(self.model.predict_proba(features)) * 100)
        else:
            self.confidence = None

    def recv(self, frame):
        # Ask the browser for a smaller stream too; resize defensively on receipt.
        image = frame.to_ndarray(format="bgr24")
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        image = cv2.flip(image, 1)
        results = self.hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        with self.lock:
            status = "Show your hand to the camera"
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                self.mp_draw.draw_landmarks(image, hand, self.mp_hands.HAND_CONNECTIONS)
                landmarks = hand.landmark
                index_tip, thumb_tip = landmarks[8], landmarks[4]
                x, y = int(index_tip.x * WIDTH), int(index_tip.y * HEIGHT)
                cv2.circle(image, (x, y), 7, (0, 255, 0), -1)
                pinch_distance = np.sqrt(
                    (thumb_tip.x-index_tip.x)**2 + (thumb_tip.y-index_tip.y)**2
                )
                pinching = pinch_distance < PINCH_THRESHOLD
                index_up = self.finger_up(hand, 8, 6)
                middle_up = self.finger_up(hand, 12, 10)
                ring_up = self.finger_up(hand, 16, 14)
                pinky_up = self.finger_up(hand, 20, 18)
                open_palm = index_up and middle_up and ring_up and pinky_up

                if open_palm and not pinching:
                    self.clear_frames += 1
                    status = "Hold open palm to clear"
                    if self.clear_frames >= 22 and not self.clear_latched:
                        self.canvas[:] = 0
                        self.predicted_digit = self.confidence = None
                        self.previous_point = None
                        self.drawing = False
                        self.clear_latched = True
                        status = "Canvas cleared"
                else:
                    self.clear_frames = 0
                    self.clear_latched = False

                inside_box = BOX_X <= x <= BOX_X+BOX_SIZE and BOX_Y <= y <= BOX_Y+BOX_SIZE
                if pinching and inside_box:
                    status = "Drawing... release pinch to predict"
                    self.drawing = True
                    current_point = (x, y)
                    if self.previous_point is not None:
                        cv2.line(self.canvas, self.previous_point, current_point,
                                 (255, 255, 255), 12, cv2.LINE_AA)
                    self.previous_point = current_point
                else:
                    if self.drawing:
                        self.drawing = False
                        self.previous_point = None
                        self.predict()
                        status = "Prediction complete"
                    else:
                        self.previous_point = None
            else:
                self.previous_point = None

            cv2.addWeighted(image, 1.0, self.canvas, 1.0, 0, image)
            cv2.rectangle(image, (BOX_X, BOX_Y), (BOX_X+BOX_SIZE, BOX_Y+BOX_SIZE),
                          (255, 220, 0), 2)
            cv2.putText(image, "AIR-DRAWN DIGIT RECOGNITION", (55, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.putText(image, status, (10, HEIGHT-10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 255, 255), 1)
            if self.predicted_digit is not None:
                label = f"Predicted: {self.predicted_digit}"
                if self.confidence is not None:
                    label += f" | Confidence: {self.confidence:.1f}%"
                cv2.putText(image, label, (10, 58), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 80, 255), 2)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

st.title("✍️ Air-Drawn Digit Recognition")
st.write(
    "Draw a digit from **0 to 9** in the air using your index finger. "
    "MediaPipe tracks your hand and your trained K-Nearest Neighbors model "
    "predicts the digit."
)

try:
    model = load_model()
    st.success(f"Trained model loaded · {len(model.classes_)} digit classes · "
               f"{model.n_features_in_} input features")
except Exception as exc:
    st.error(
        "The trained model could not be loaded. Confirm that trained_model.pkl "
        "is present and Git LFS has downloaded the actual model file."
    )
    st.exception(exc)
    st.stop()

left, right = st.columns([3, 2])
with left:
    st.subheader("Live camera")
    ctx = webrtc_streamer(
        key="air-drawn-digit-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        video_processor_factory=AirDrawingProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": WIDTH},
                "height": {"ideal": HEIGHT},
                "frameRate": {"ideal": 15, "max": 15},
            },
            "audio": False,
        },
        async_processing=False,
    )
    st.caption("Allow camera access in your browser. Use Start to begin and Stop to end the session.")

with right:
    st.subheader("How to use")
    st.markdown(
        "1. Click **Start** and allow webcam access.\n"
        "2. Keep your hand visible inside the camera frame.\n"
        "3. Touch your **thumb and index finger** together to draw.\n"
        "4. Move your index finger to write a digit inside the box.\n"
        "5. Release the pinch to recognize the digit.\n"
        "6. Show an **open palm** for about one second to clear the canvas."
    )
    st.info("Draw one digit at a time, slowly and clearly, inside the yellow box.")

st.divider()
st.caption("Built with Python, OpenCV, MediaPipe, Streamlit, WebRTC and Scikit-learn · Original trained KNN model")
