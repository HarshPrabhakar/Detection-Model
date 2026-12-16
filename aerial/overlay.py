"""Presentation only. Keep every prediction and its original score."""
import cv2

INK = (32, 23, 15)
WHITE = (252, 249, 244)
PALETTE = [(230, 218, 90), (98, 195, 255), (210, 154, 229), (164, 223, 150)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def intersects(a, b, gap=3):
    return (a[0] < b[2]+gap and b[0] < a[2]+gap and
            a[1] < b[3]+gap and b[1] < a[3]+gap)


def positions(box, width, height, w, h):
    x, y, r, b = box
    left = max(0, min(x, w-width))
    top = max(0, min(y, h-height))
    for u, v in [(left, y-height-4), (left, b+4), (r+4, top), (x-width-4, top)]:
        if 0 <= u <= w-width and 0 <= v <= h-height:
            yield u, v, u+width, v+height
    for v in sorted(range(0, h-height+1, height+4), key=lambda t: abs(t-y)):
        yield left, v, left+width, v+height


def draw(frame, detections, source_size=None):
    h, w = frame.shape[:2]
    sw, sh = source_size or (w, h)
    scale = max(.39, min(.85, h/950))
    stroke = 1 if scale < .7 else 2
    pad = max(4, round(scale*10))
    boxes = [(round(x*w/sw), round(y*h/sh), round(r*w/sw), round(b*h/sh))
             for x, y, r, b in (item["xyxy"] for item in detections)]
    labels = []
    for index, (box, item) in enumerate(zip(boxes, detections)):
        color = PALETTE[index % len(PALETTE)]
        for ink, thickness in [(INK, stroke+2), (color, stroke)]:
            cv2.rectangle(frame, box[:2], box[2:], ink, thickness)
        text = f"{item['label']}  {item['score']:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, FONT, scale, stroke)
        width, height = tw+3*pad, th+baseline+2*pad
        for rect in positions(box, width, height, w, h):
            if any(intersects(rect, other) for other in labels):
                continue
            if any(intersects(rect, other) for other in boxes):
                continue
            labels.append(rect)
            x, y, r, b = rect
            cv2.rectangle(frame, (x,y), (r-1,b-1), INK, -1)
            cv2.rectangle(frame, (x,y), (x+pad-2,b-1), color, -1)
            cv2.putText(frame, text, (x+2*pad,y+pad+th), FONT, scale,
                        WHITE, stroke, cv2.LINE_AA)
            break
    return labels
