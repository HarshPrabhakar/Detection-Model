"""Inference for the bundled YOLOv2-style MobileNetV2 checkpoints."""
from aerial.versions import latest
import cv2
from .overlay import draw
import torch
from torch import nn
from torchvision.models import mobilenet_v2
from torchvision.ops import batched_nms, box_convert

CLASSES = ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER")
SIZES = {"IR": 256, "V": 416}
ANCHORS = torch.tensor([[.035,.035], [.09,.065], [.2,.15], [.4,.3]])


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        base = mobilenet_v2()
        self.encoder = base.features[:14].requires_grad_(False)
        self.head = nn.Sequential(
            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(.1),
            nn.Conv2d(128, len(ANCHORS)*9, 1))
        with torch.no_grad():
            self.head[-1].bias[4::9] = -4

    def forward(self, x):
        return self.predict_features(self.encoder(x))

    def predict_features(self, features):
        z = self.head(features)
        b, _, h, w = z.shape
        return z.view(b, -1, 9, h, w).permute(0,1,3,4,2)


def transform(frame, size):
    rgb = cv2.resize(frame, (size, size))[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2,0,1).float()/255
    return (x - torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


def decode(p, threshold):
    n = p.size(1)
    grid = torch.arange(n,device=p.device)
    xy = (torch.stack(torch.meshgrid(grid,grid,indexing="xy"),-1)+p[...,:2].sigmoid())/n
    wh = p[...,2:4].clamp(-6,6).exp()*ANCHORS.to(p)[:,None,None]
    prob,cls = p[...,5:].softmax(-1).max(-1)
    scores = prob*p[...,4].sigmoid()
    mask = scores >= threshold
    boxes = box_convert(torch.cat((xy,wh),-1)[mask],"cxcywh","xyxy").clamp(0,1)
    scores,cls = scores[mask],cls[mask]
    keep = batched_nms(boxes,scores,cls,.45)
    return boxes[keep],scores[keep],cls[keep]


class Predictor:
    def __init__(self, sensor="V", threshold=None, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and PyTorch build.")
        self.device = torch.device(device)
        checkpoint = torch.load(latest(sensor), map_location="cpu", weights_only=True)
        if checkpoint["sensor"] != sensor:
            raise ValueError("Checkpoint sensor mismatch")
        self.model = Detector()
        self.model.load_state_dict(checkpoint["state"])
        self.model.to(self.device).eval()
        self.threshold = checkpoint.get("threshold", .3) if threshold is None else threshold
        self.size = SIZES[sensor]

    @torch.inference_mode()
    def __call__(self, frame):
        """Return pixel xyxy boxes, labels and scores for a BGR frame."""
        pred = self.model(transform(frame, self.size)[None].to(self.device))[0]
        boxes, scores, classes = decode(pred, self.threshold)
        h, w = frame.shape[:2]
        pixels = (boxes.cpu() * torch.tensor([w, h, w, h])).int()
        return [{"label": CLASSES[c], "score": float(s), "xyxy": box.tolist()}
                for box, s, c in zip(pixels, scores.cpu(), classes.cpu())]
