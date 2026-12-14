"""Single-object dataset training and multi-box inference with a YOLOv2-style head."""
import argparse
import random
import warnings
from pathlib import Path

import cv2
import torch
from mcos_decoder import load_groundtruth
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2
from torchvision.ops import batched_nms, box_convert, box_iou

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
CLASSES = ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER")
SIZES = {"IR": 256, "V": 416}
ANCHORS = torch.tensor([[.035,.035], [.09,.065], [.2,.15], [.4,.3]])


class Detector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        base = mobilenet_v2()
        if pretrained:
            base.load_state_dict(torch.load(RUN / "mobilenet.pth", weights_only=True))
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


def samples(sensor, limit, stride, validation=False):
    folder = ROOT / "Data" / ("Video_" + sensor)
    for cls, name in enumerate(CLASSES):
        paths = sorted(folder.glob(f"{sensor}_{name}_*.mp4"))
        random.Random(42).shuffle(paths)
        if not paths:
            raise FileNotFoundError(name)
        split = max(1,len(paths)//5)
        paths = paths[:split] if validation else paths[split:]
        for path in paths[:limit]:
            labels = load_groundtruth(str(path.with_name(path.stem+"_LABELS.mat")))
            cap = cv2.VideoCapture(str(path))
            try:
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not any(labels) or abs(frames-len(labels)) > 1:
                    warnings.warn(f"Skipping unreliable labels for {path.name}")
                    continue
                for i, box in enumerate(labels[:frames]):
                    if not cap.grab():
                        raise ValueError(f"Missing frame {i} in {path}")
                    if i % stride:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(path)
                    target = torch.zeros(5)
                    if box is not None:
                        x,y,w,h = box
                        height,width = frame.shape[:2]
                        corners = torch.tensor([(x-1)/width,(y-1)/height,
                                                (x-1+w)/width,(y-1+h)/height]).clamp(0,1)
                        target[:4] = box_convert(corners,"xyxy","cxcywh")
                        if target[2:4].min() <= 0:
                            raise ValueError((path,i,box))
                        target[4] = cls
                    yield transform(frame,SIZES[sensor]), target
            finally:
                cap.release()


def loss(pred, targets):
    n = pred.size(2)
    anchors = ANCHORS.to(pred)
    valid = targets[:,2] > 0
    obj = torch.zeros_like(pred[...,4])
    extra = 0
    if valid.any():
        xy = targets[valid,:2]*n
        wh = targets[valid,2:4]
        inter = torch.minimum(wh[:,None],anchors).prod(-1)
        a = (inter/(wh.prod(-1,keepdim=True)+anchors.prod(-1)-inter)).argmax(1)
        x,y = xy.long().T
        idx = (valid.nonzero().flatten(),a,y,x)
        obj[idx] = 1
        p = pred[idx]
        extra = 5*(F.mse_loss(p[:,:2].sigmoid(),xy.frac()) +
                   F.smooth_l1_loss(p[:,2:4],(wh/anchors[a]).log()))
        extra += F.cross_entropy(p[:,5:],targets[valid,4].long())
    conf = F.binary_cross_entropy_with_logits(pred[...,4],obj,reduction="none")
    return extra + (conf*torch.where(obj.bool(),2.,.1)).sum()/len(pred)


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


@torch.no_grad()
def evaluate(model, sensor, threshold):
    tp = fp = fn = 0
    for image,target in samples(sensor,None,60,True):
        p = model(image[None].to(next(model.parameters()).device))[0]
        boxes,_,cls = decode(p,threshold)
        drones = boxes[cls == CLASSES.index("DRONE")]
        positive = int(target[4]) == CLASSES.index("DRONE")
        truth = box_convert(target[None,:4],"cxcywh","xyxy")
        match = int(positive and (box_iou(drones.cpu(),truth) >= .5).any().item())
        tp += match
        fp += len(drones)-match
        fn += int(positive)-match
    print(f"{sensor} TP={tp} FP={fp} FN={fn} precision={tp/max(1,tp+fp):.3f} recall={tp/max(1,tp+fn):.3f}")


@torch.no_grad()
def detect(model, frame, sensor, threshold):
    x = transform(frame,SIZES[sensor]).to(next(model.parameters()).device)
    p = model(x[None])[0]
    boxes,scores,cls = decode(p,threshold)
    h,w = frame.shape[:2]
    for i in range(len(scores)):
        x1,y1,x2,y2 = (boxes[i].cpu()*torch.tensor([w,h,w,h])).int().tolist()
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,f"{CLASSES[cls[i]]} {scores[i]:.2f}",(x1,max(16,y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    return frame


def train(args, device):
    from itertools import batched
    model = Detector(pretrained=True).to(device)
    model.encoder.eval()
    optimizer = torch.optim.AdamW(model.head.parameters(),lr=.001)
    def encode(validation):
        # Frozen features fit in memory for sparse sampling on CPU.
        data = samples(args.sensor,args.limit,args.stride,validation)
        for batch in batched(data,8):
            images,targets = (torch.stack(t) for t in zip(*batch))
            features = model.encoder(images.to(device)).cpu()
            yield from zip(features,targets)

    training = list(encode(False))
    validation = list(encode(True))
    if not training or not validation:
        raise ValueError("No usable clips in a split. Increase --limit.")
    best = float("inf")
    for epoch in range(args.epochs):
        random.shuffle(training)
        for train_mode, data in [(True,training),(False,validation)]:
            model.head.train(train_mode)
            total = 0
            with torch.set_grad_enabled(train_mode):
                for batch in batched(data,8):
                    features,targets = (torch.stack(t).to(device) for t in zip(*batch))
                    pred = model.predict_features(features)
                    value = loss(pred,targets)
                    if not value.isfinite():
                        raise ValueError("Nonfinite loss")
                    if train_mode:
                        optimizer.zero_grad()
                        value.backward()
                        optimizer.step()
                    total += value.item()*len(batch)
            avg = total/len(data)
            print(epoch+1,"train" if train_mode else "validation",len(data),
                  f"loss {avg:.4f}",flush=True)
        if avg < best:
            best = avg
            torch.save(dict(sensor=args.sensor,state=model.state_dict()),args.weights)


def predict(args, device):
    checkpoint = torch.load(args.weights,map_location="cpu",weights_only=True)
    model = Detector()
    model.load_state_dict(checkpoint["state"])
    model.to(device).eval()
    if args.action == "evaluate":
        return evaluate(model,checkpoint["sensor"],args.threshold)
    show = args.show or args.output is None
    if args.output and args.output.resolve() == args.video.resolve():
        raise ValueError("Choose a separate output path")
    if show:
        import pygame
        pygame.display.init()
        clock = pygame.time.Clock()
        screen = None
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000:
        fps = 30
    writer = None
    count = 0
    try:
        while True:
            ok,frame = cap.read()
            if not ok:
                break
            if args.output and writer is None:
                writer = cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps,frame.shape[1::-1])
                if not writer.isOpened():
                    raise OSError(args.output)
            frame = detect(model,frame,checkpoint["sensor"],args.threshold)
            count += 1
            if writer is not None:
                writer.write(frame)
            if show:
                size = frame.shape[1::-1]
                if screen is None:
                    desktop = pygame.display.get_desktop_sizes()[0]
                    scale = min(2, .9*desktop[0]/size[0], .85*desktop[1]/size[1])
                    screen = pygame.display.set_mode(tuple(int(v*scale) for v in size))
                    pygame.display.set_caption(f"{args.video.name} | Space: pause/resume | Q or Esc: quit")
                surface = pygame.image.frombuffer(frame, size, "BGR")
                pygame.transform.scale(surface.convert(), screen.get_size(), screen)
                pygame.display.flip()
                paused = False
                while True:
                    clock.tick(30 if paused else fps)
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            return
                        if event.type == pygame.KEYDOWN:
                            if event.key in (pygame.K_q, pygame.K_ESCAPE):
                                return
                            if event.key == pygame.K_SPACE:
                                paused = not paused
                    if not paused:
                        break
    finally:
        cap.release()
        if show:
            pygame.display.quit()
        if writer is not None:
            writer.release()
    if not count:
        raise ValueError(args.video)
    print(f"Wrote {count} frames to {args.output}" if writer else f"Displayed {count} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action",required=True)
    training = commands.add_parser("train")
    training.add_argument("sensor",choices=SIZES)
    training.add_argument("--epochs",type=int,default=10)
    training.add_argument("--stride",type=int,default=60)
    training.add_argument("--limit",type=int,help="clips per class")
    prediction = commands.add_parser("predict")
    prediction.add_argument("video",type=Path)
    prediction.add_argument("--output",type=Path,help="Save annotated video")
    prediction.add_argument("--show",action="store_true",help="Preview while saving (automatic without --output)")
    prediction.add_argument("--threshold",type=float,default=.3)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--threshold",type=float,default=.3)
    for command in (training,prediction,evaluation):
        command.add_argument("--weights",type=Path,required=True)
    args = parser.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    RUN.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.action == "train":
        if min(args.stride,args.epochs,args.limit or 1)<1 or args.limit == 0:
            parser.error("Training arguments must be positive")
        train(args,device)
    else:
        predict(args,device)
