"""One annotated object or background per frame. Count duplicate detections as FP."""
import torch
from torchvision.ops import box_convert, box_iou


def counts(result, target, classes):
    boxes, scores, labels = (t.cpu() for t in result)
    out = torch.zeros(len(classes), 3, dtype=torch.long)
    out[:, 1] = torch.bincount(labels, minlength=len(classes))
    if target[2] > 0:
        c = int(target[4])
        truth = box_convert(target[None, :4], "cxcywh", "xyxy")
        match = int((box_iou(boxes[labels == c], truth) >= .5).any())
        out[c, 0] = match
        out[c, 1] -= match
        out[c, 2] = 1 - match
    return out


def scores(row):
    tp, fp, fn = row.tolist()
    return tp/max(1,tp+fp), tp/max(1,tp+fn), 2*tp/max(1,2*tp+fp+fn)


def report(total, classes):
    for name, row in zip((*classes, "ALL"), [*total, total.sum(0)]):
        p, r, f = scores(row)
        print(f"{name:11} {str(row.tolist()):18} P={p:.3f} R={r:.3f} F1={f:.3f}")


THRESHOLDS = (.3, .45, .6, .7, .8, .9, .95)


def threshold_tables(classes):
    return {t: torch.zeros(len(classes), 3, dtype=torch.long) for t in THRESHOLDS}


def accumulate(tables, result, target, classes):
    # NMS is score ordered. Removing low scores after NMS gives the same survivors.
    boxes, conf, labels = result
    for t, table in tables.items():
        mask = conf >= t
        table += counts((boxes[mask], conf[mask], labels[mask]), target, classes)


def macro_f1(table):
    return sum(scores(row)[2] for row in table) / len(table)
