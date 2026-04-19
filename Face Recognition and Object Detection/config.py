"""
Central configuration for the Surveillance System.
All tunable parameters live here — no magic numbers scattered in modules.
"""

# ─── Input ────────────────────────────────────────────────────────────────────
INPUT_SOURCE = 0                   # 0 = webcam, or path to video file
FRAME_SKIP = 1                     # Process every Nth frame (1 = every frame)
RESIZE_WIDTH = 640                 # Resize input for faster inference (0 = no resize)

# ─── Detector Switch ──────────────────────────────────────────────────────────
# "yolo"  → fast, fixed 80 COCO classes, runs every frame
# "gdino" → slow, detects ANYTHING, runs every frame (not recommended for live)
DETECTOR = "yolo"

# ─── Object Detection (YOLO) ──────────────────────────────────────────────────
YOLO_MODEL = "yolov8s.pt"          # yolov8n/s/m/l/x — trade speed vs accuracy
YOLO_CONF_THRESHOLD = 0.3
YOLO_IOU_THRESHOLD = 0.45
SUBOBJECT_CLASSES = {"person", "car"}  # Classes that trigger sub-object detection
DETECT_SUBOBJECTS = False          # Disable by default (expensive); enable if needed

# ─── Grounding DINO ───────────────────────────────────────────────────────────
GDINO_MODEL = "IDEA-Research/grounding-dino-tiny"   # tiny=faster, base=more accurate
GDINO_BOX_THRESHOLD = 0.3         # min confidence to show a box
GDINO_TEXT_THRESHOLD = 0.25       # min label confidence

# Used for full-frame GDINO mode (DETECTOR="gdino") — separate items with " . "
GDINO_PROMPT = (
    "person . face . hand . "
    "car . motorcycle . bicycle . bus . truck . "
    "bag . handbag . purse . backpack . suitcase . wallet . "
    "phone . mobile phone . laptop . tablet . "
    "debit card . credit card . id card . "
    "keys . watch . glasses . sunglasses . "
    "bottle . cup . pen . book . umbrella . "
    "knife . scissors . gun . "
    "money . coin . "
    "chair . table . door . window"
)

# Used for ROI query mode (drag-to-identify) — broad so it can name anything
GDINO_QUERY_PROMPT = (
    "person . face . hand . finger . "
    "car . motorcycle . bicycle . bus . truck . vehicle . "
    "bag . handbag . purse . backpack . suitcase . wallet . luggage . "
    "phone . mobile phone . laptop . computer . tablet . keyboard . mouse . screen . "
    "debit card . credit card . id card . card . "
    "keys . key . watch . glasses . sunglasses . headphones . earphones . "
    "bottle . cup . mug . glass . bowl . plate . spoon . fork . knife . "
    "pen . pencil . book . notebook . paper . "
    "umbrella . hat . cap . shirt . shoes . "
    "scissors . gun . weapon . "
    "money . coin . cash . "
    "chair . table . desk . door . window . sofa . bed . "
    "food . fruit . vegetable . "
    "plant . flower . tree . "
    "animal . dog . cat . bird . "
    "fire . smoke . "
    "box . container . bag"
)

# Enable drag-to-identify feature (kept for reference, replaced by side panel)
ENABLE_ROI_QUERY = False

# ─── Face Detection ───────────────────────────────────────────────────────────
CAFFE_PROTO = "models/deploy.prototxt"
CAFFE_MODEL = "models/res10_300x300_ssd_iter_140000.caffemodel"
FACE_CONF_THRESHOLD = 0.5
FACE_SKIP = 1                      # Run face detection every Nth frame (1 = every frame)
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (30, 30)
ENABLE_PROFILE_FACE = False        # Haar cascade for side-face (slow — disable for speed)
ENABLE_GLASSES_DETECTION = True    # Detect glasses via GDINO on face crops (background thread)
GLASSES_GDINO_PROMPT = "glasses . sunglasses . spectacles . eyeglasses"

# ─── Tracking ─────────────────────────────────────────────────────────────────
IOU_THRESHOLD = 0.4                # Min IoU to match a detection to an existing track
MAX_LOST_FRAMES = 15               # Drop a track after this many consecutive misses

# ─── Output ───────────────────────────────────────────────────────────────────
SHOW_WINDOW = True
OUTPUT_VIDEO_PATH = "output/annotated_output.mp4"
OUTPUT_JSON_PATH = "output/detections.json"
LOG_JSON = True                    # Write per-frame JSON log
SAVE_OUTPUT_VIDEO = False   # system Python on macOS lacks H.264 encoder; enable with conda/brew OpenCV

# ─── Alerts ───────────────────────────────────────────────────────────────────
ENABLE_ALERTS = True
UNKNOWN_FACE_ALERT = True          # Alert when a face is detected (no identity yet)
ALERT_LOG_PATH = "output/alerts.log"

# ─── Performance ──────────────────────────────────────────────────────────────
USE_GPU = True                     # Use CUDA if available; falls back to CPU
FPS_DISPLAY = True
