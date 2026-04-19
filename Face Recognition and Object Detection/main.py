"""
Entry point for the Surveillance System.

Three concurrent threads:
  Camera thread   — continuously reads the latest frame (ThreadedCapture)
  Detection thread — runs YOLO + face detection + DeepSORT at model speed
  Main thread     — renders and displays at full FPS, never waits for inference
"""

import sys
import cv2
import threading
import time

import config
from input_pipeline.capture import ThreadedCapture
from face_recognition.detector import FaceDetector
from tracking.tracker import DeepSORTTracker
from output.renderer import FrameRenderer
from utils.logger import AlertLogger, FPSMeter
from utils.side_panel import SidePanel

if config.DETECTOR == "gdino":
    from object_detection.grounding_dino import GroundingDINODetector as ObjectDetector
else:
    from object_detection.detector import ObjectDetector


def _bbox_contains(outer, inner) -> bool:
    return (inner[0] >= outer[0] and inner[1] >= outer[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def _build_frame_data(frame_id, objects, faces, tracks) -> dict:
    track_map = {tuple(t.bbox): t.track_id for t in tracks}

    obj_records = []
    for det in objects:
        obj_records.append({
            "class_name": det.class_name,
            "confidence": round(det.confidence, 3),
            "bbox": det.bbox,
            "track_id": track_map.get(tuple(det.bbox)),
            "sub_objects": [
                {"class_name": s.class_name, "confidence": round(s.confidence, 3), "bbox": s.bbox}
                for s in det.sub_objects
            ],
        })

    face_records = []
    for face in faces:
        parent_id = None
        for t in tracks:
            if _bbox_contains(t.bbox, face.bbox):
                parent_id = t.track_id
                break
        face_records.append({
            "bbox": face.bbox,
            "confidence": round(face.confidence, 3),
            "method": face.method,
            "has_glasses": face.has_glasses,
            "parent_track_id": parent_id,
        })

    return {"frame_id": frame_id, "objects": obj_records, "faces": face_records}


def run(source=None):
    capture   = ThreadedCapture(source)
    obj_det   = ObjectDetector()
    face_det  = FaceDetector()
    tracker   = DeepSORTTracker()
    renderer  = FrameRenderer(capture.width, capture.height, capture.fps)
    alerts    = AlertLogger()
    fps_meter = FPSMeter()
    det_fps   = FPSMeter()
    panel     = SidePanel()

    _lock      = threading.Lock()
    _annotated = {"frame": None, "data": {"objects": [], "faces": []}}
    _frame_id  = [0]

    def detection_loop():
        while not capture.stopped:
            raw = capture.read()
            if raw is None:
                time.sleep(0.005)
                continue

            _frame_id[0] += 1
            fid = _frame_id[0]

            objects = obj_det.detect(raw)
            faces   = face_det.detect(raw)

            person_dets = [d for d in objects if d.class_name == "person"]
            tracks = tracker.update(person_dets, raw)

            frame_data = _build_frame_data(fid, objects, faces, tracks)

            if faces:
                alerts.face_detected(fid, len(faces))

            annotated = renderer.render(raw, frame_data,
                                        highlight_class=panel.selected_class)
            det_fps.tick()

            with _lock:
                _annotated["frame"] = annotated
                _annotated["data"]  = frame_data

            renderer.log_frame(frame_data)

    det_thread = threading.Thread(target=detection_loop, daemon=True)
    det_thread.start()

    WINDOW = "Surveillance System"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            panel.on_click(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            panel.on_right_click(x, y)

    cv2.setMouseCallback(WINDOW, on_mouse)

    print(f"[Main] Source: {capture.source}  {capture.width}x{capture.height}  FPS: {capture.fps}")
    print("[Main] Press 'q' to quit.")

    # Block until detection thread produces its first result
    while _annotated["frame"] is None and not capture.stopped:
        time.sleep(0.01)

    while not capture.stopped:
        with _lock:
            frame  = _annotated["frame"]
            fdata  = _annotated["data"]

        if frame is None:
            time.sleep(0.005)
            continue

        display_fps = fps_meter.tick()

        if config.FPS_DISPLAY:
            cv2.putText(frame, f"FPS: {display_fps:.0f}  Det: {det_fps.fps:.0f}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)

        combined = panel.build(frame, fdata["objects"], fdata["faces"])
        renderer.write_frame(frame)

        cv2.imshow(WINDOW, combined)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    renderer.finalize()
    alerts.close()
    cv2.destroyAllWindows()
    print("[Main] Done.")


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else None
    run(source)
