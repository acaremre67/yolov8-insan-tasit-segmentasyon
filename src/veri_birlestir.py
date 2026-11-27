import json
import random
import shutil
from pathlib import Path
from PIL import Image

random.seed(42)

LABEL_MAP = {
    "insan": 0,
    "tasit": 1,
}


def merge_datasets(
    raw_json_dir: Path,
    base_dataset_dir: Path,
    train_ratio: float = 0.8,
) -> None:
    pairs = []
    missing_img = 0

    for jf in sorted(raw_json_dir.rglob("*.json")):
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        img_path = None
        candidates = []
        if data.get("imagePath"):
            candidates.append(jf.parent / Path(data["imagePath"]).name)
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidates.append(jf.with_suffix(ext))

        for c in candidates:
            if c.exists():
                img_path = c
                break

        if img_path is None:
            missing_img += 1
            continue

        with Image.open(img_path) as im:
            w, h = im.size

        yolo_lines = []
        for shape in data.get("shapes", []):
            lbl_key = str(shape.get("label", "")).strip().lower()
            if lbl_key not in LABEL_MAP:
                continue

            cls_id = LABEL_MAP[lbl_key]
            pts = shape.get("points", [])
            stype = shape.get("shape_type", "polygon")

            if stype == "rectangle" and len(pts) >= 2:
                x1, y1 = pts[0]
                x2, y2 = pts[1]
                xmin, xmax = sorted([x1, x2])
                ymin, ymax = sorted([y1, y2])
                pts = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]

            if len(pts) < 3:
                continue

            coords = []
            for x, y in pts:
                nx = min(max(float(x) / w, 0.0), 1.0)
                ny = min(max(float(y) / h, 0.0), 1.0)
                coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

            yolo_lines.append(f"{cls_id} " + " ".join(coords))

        pairs.append((img_path, "\n".join(yolo_lines) + ("\n" if yolo_lines else "")))

    random.shuffle(pairs)
    split_idx = int(len(pairs) * train_ratio)
    splits = {
        "train": pairs[:split_idx],
        "val": pairs[split_idx:],
    }

    for split_name, items in splits.items():
        img_out = base_dataset_dir / split_name / "images"
        lbl_out = base_dataset_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for idx, (img_p, txt_str) in enumerate(items):
            stem = f"ark_{split_name}_{idx:04d}"
            shutil.copy2(img_p, img_out / f"{stem}{img_p.suffix.lower()}")
            with open(lbl_out / f"{stem}.txt", "w", encoding="utf-8") as lf:
                lf.write(txt_str)

    print(f"Islenen kare: {len(pairs)} | Gorseli bulunamayan JSON: {missing_img}")


if __name__ == "__main__":
    merge_datasets(
        raw_json_dir=Path("/content/arkadas_raw"),
        base_dataset_dir=Path("/content/dataset"),
    )