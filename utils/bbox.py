import cv2
import numpy as np

def draw_boxes_np(img_np, boxes_xyxy, labels=None, confs=None, color=(0, 192, 0), thickness=2):
    out = img_np.copy()

    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

        # 라벨 + confidence 표시
        if labels is not None and confs is not None:
            label_text = f"{labels[i]} {confs[i]:.2f}"
            # 박스 위에 클래스명과 신뢰도 표시
            cv2.putText(out, label_text, (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return out

def detect_text_only(model, img_np):
    result = model.predict(img_np, device="mps", verbose=False)[0]
    
    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    names = result.names

    # text만 남기기
    filtered = [(b, names[c], conf) for b, c, conf in zip(boxes, classes, confs) if names[c] == "text"]

    # 박스가 없으면 원본 이미지 반환
    if len(filtered) == 0:
        return img_np

    # 박스 그리기
    boxes, labels, confs = zip(*filtered)
    vis = draw_boxes_np(img_np, boxes, labels, confs)

    return vis, (img_np, boxes)
