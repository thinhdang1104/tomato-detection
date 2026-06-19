from pathlib import Path
import csv

from ultralytics import YOLO


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    model_path = root / "runs" / "tomato_disease_detect_20260619_gpu" / "weights" / "best.pt"
    images_dir = root / "data" / "test" / "images"
    labels_dir = root / "data" / "test" / "labels"
    out_dir = root / "runs" / "inference" / "tomato_disease_detect_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "hard_cases_anthracnose_bacterialspot.csv"

    model = YOLO(str(model_path))
    name_to_id = {v: k for k, v in model.names.items()}
    target_names = ["Anthracnose", "Bacterial_Spot"]
    target_ids = [name_to_id[n] for n in target_names if n in name_to_id]
    if len(target_ids) != 2:
        raise ValueError(f"Target classes not found in model names: {model.names}")

    rows: list[dict[str, int | str]] = []
    summary = {tid: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0} for tid in target_ids}

    img_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    for img_path in img_files:
        result = model.predict(source=str(img_path), conf=0.25, imgsz=640, verbose=False)[0]

        preds: list[tuple[int, list[float]]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                if cls_id in target_ids:
                    preds.append((cls_id, box.xyxy[0].tolist()))

        label_path = labels_dir / f"{img_path.stem}.txt"
        gts: list[tuple[int, list[float]]] = []
        if label_path.exists():
            with label_path.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    if cls_id not in target_ids:
                        continue
                    xc, yc, w, h = map(float, parts[1:5])
                    width, height = result.orig_shape[1], result.orig_shape[0]
                    x1 = (xc - w / 2) * width
                    y1 = (yc - h / 2) * height
                    x2 = (xc + w / 2) * width
                    y2 = (yc + h / 2) * height
                    gts.append((cls_id, [x1, y1, x2, y2]))

        fp_total = 0
        fn_total = 0
        for target_id in target_ids:
            g_cls = [b for c, b in gts if c == target_id]
            p_cls = [b for c, b in preds if c == target_id]
            summary[target_id]["gt"] += len(g_cls)
            summary[target_id]["pred"] += len(p_cls)

            matched_g: set[int] = set()
            matched_p: set[int] = set()
            for pi, pred_box in enumerate(p_cls):
                best_iou = 0.0
                best_gi = -1
                for gi, gt_box in enumerate(g_cls):
                    if gi in matched_g:
                        continue
                    current_iou = iou_xyxy(pred_box, gt_box)
                    if current_iou > best_iou:
                        best_iou = current_iou
                        best_gi = gi
                if best_iou >= 0.5 and best_gi >= 0:
                    matched_p.add(pi)
                    matched_g.add(best_gi)

            tp = len(matched_p)
            fp = len(p_cls) - tp
            fn = len(g_cls) - len(matched_g)
            summary[target_id]["tp"] += tp
            summary[target_id]["fp"] += fp
            summary[target_id]["fn"] += fn
            fp_total += fp
            fn_total += fn

        hard_score = fp_total + fn_total
        if hard_score > 0:
            rows.append(
                {
                    "image": img_path.name,
                    "hard_score": hard_score,
                    "fp_total": fp_total,
                    "fn_total": fn_total,
                }
            )

    rows.sort(key=lambda x: (int(x["hard_score"]), int(x["fn_total"]), int(x["fp_total"])), reverse=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "hard_score", "fp_total", "fn_total"])
        writer.writeheader()
        writer.writerows(rows[:50])

    print(f"Hard-case CSV: {out_csv}")
    print("Top hard images:")
    for row in rows[:10]:
        print(row)

    print("\nClass summary:")
    for target_id in target_ids:
        print(model.names[target_id], summary[target_id])


if __name__ == "__main__":
    main()
