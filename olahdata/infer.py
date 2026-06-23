import argparse
from pathlib import Path

import cv2
import torch
import torchvision
from PIL import Image
from torchvision.transforms import functional as TF


def build_model(num_classes: int):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None, box_score_thresh=0.05)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference Faster R-CNN untuk 1 gambar atau webcam.")
    parser.add_argument("--checkpoint", default="model_fasterrcnn/best_fasterrcnn.pth")
    parser.add_argument("--source", default="0", help="0 = webcam, atau path gambar")
    parser.add_argument("--confidence", type=float, default=0.30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    classes = ckpt["classes"]
    num_classes = max(int(k) for k in classes.keys()) + 1 if classes else 2
    model = build_model(num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def predict(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        tensor = TF.to_tensor(pil).to(device)
        pred = model([tensor])[0]
        boxes = pred["boxes"].detach().cpu()
        labels = pred["labels"].detach().cpu()
        scores = pred["scores"].detach().cpu()
        out = []
        for box, label, score in zip(boxes, labels, scores):
            if float(score) < args.confidence:
                continue
            out.append((box.tolist(), int(label), float(score)))
        return out

    if args.source == "0":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Webcam tidak bisa dibuka.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for box, label, score in predict(frame):
                x1, y1, x2, y2 = map(int, box)
                name = classes.get(str(label), classes.get(label, str(label)))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} {score:.2f}", (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Faster R-CNN", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    img_path = Path(args.source)
    if not img_path.exists():
        raise RuntimeError(f"File tidak ditemukan: {img_path}")
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise RuntimeError("Gambar tidak dapat dibaca.")
    detections = predict(frame)
    print(f"Deteksi lolos threshold ({args.confidence:.2f}): {len(detections)}")
    for box, label, score in detections:
        x1, y1, x2, y2 = map(int, box)
        name = classes.get(str(label), classes.get(label, str(label)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} {score:.2f}", (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    out_path = img_path.with_name(f"{img_path.stem}_pred.jpg")
    cv2.imwrite(str(out_path), frame)
    print(f"Hasil disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
