from pathlib import Path
import time
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model.pt"
SOURCE = str(BASE_DIR / "test_video.mp4")  

CONF_THRES = 0.40
IMGSZ = 640

# True yaparsan ekrandaki dortgen bolge icindeki nesneleri ayrica sayar
BOLGE_AKTIF = False
BOLGE_NORM = [
    (0.25, 0.25),
    (0.75, 0.25),
    (0.75, 0.80),
    (0.25, 0.80),
]


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    cap = cv2.VideoCapture(0 if SOURCE == "0" else SOURCE)

    if not cap.isOpened():
        raise FileNotFoundError(f"Kaynak acilamadi: {SOURCE}")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        poly_pts = np.array(
            [(int(px * w), int(py * h)) for px, py in BOLGE_NORM],
            dtype=np.int32,
        )

        if BOLGE_AKTIF:
            cv2.polylines(
                frame,
                [poly_pts],
                isClosed=True,
                color=(0, 255, 255),
                thickness=2,
            )

        results = model.predict(
            source=frame,
            conf=CONF_THRES,
            imgsz=IMGSZ,
            verbose=False,
        )
        r = results[0]

        toplam_insan = 0
        toplam_tasit = 0
        bolge_ici_sayisi = 0

        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf_val = float(box.conf[0])

            cx = int((x1 + x2) / 2)
            cy = int(y2)

            in_zone = False
            if BOLGE_AKTIF:
                dist = cv2.pointPolygonTest(poly_pts, (float(cx), float(cy)), False)
                if dist >= 0:
                    in_zone = True
                    bolge_ici_sayisi += 1

            if cls_name == "tasit":
                toplam_tasit += 1
                color = (0, 165, 255) if in_zone else (0, 255, 0)
            else:
                toplam_insan += 1
                color = (0, 165, 255) if in_zone else (255, 180, 0)

            tag = f"{cls_name} {conf_val:.2f}" + (" [BOLGE]" if in_zone else "")
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            top_y = max(y1 - th - 8, 0)
            cv2.rectangle(frame, (x1, top_y), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                frame,
                tag,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        panel_text = f"FPS: {fps:.1f} | insan: {toplam_insan} | tasit: {toplam_tasit}"
        if BOLGE_AKTIF:
            panel_text += f" | bolge: {bolge_ici_sayisi}"

        cv2.rectangle(frame, (10, 10), (620, 42), (0, 0, 0), -1)
        cv2.putText(
            frame,
            panel_text,
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Model Deneme (Cikmak icin Q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()