"""Single-object dataset training and multi-box inference with a YOLOv2-style head."""
import argparse
import importlib
import random
import warnings
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2
from torchvision.ops import batched_nms, box_convert, nms

from aerial.paths import ROOT, RUN, VIDEOS
from aerial.metrics import THRESHOLDS, accumulate, counts, macro_f1, report, threshold_tables
from aerial.infrared import render_ir
from aerial.overlay import draw

load_groundtruth = importlib.import_module("mcos_decoder").load_groundtruth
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
    frame = render_ir(frame)
    rgb = cv2.resize(frame, (size, size))[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2,0,1).float()/255
    return (x - torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


def samples(sensor, limit, stride, validation=False):
    folder = VIDEOS / ("Video_" + sensor)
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
                    # Alternate orientations within each training clip.
                    if not validation and (i // stride) % 2:
                        frame = cv2.flip(frame, 1)
                        if box is not None:
                            target[0] = 1 - target[0]
                    yield transform(frame,SIZES[sensor]), target
            finally:
                cap.release()


def loss(pred, targets, image_indices=None):
    """By default each image has one target. Packed boxes supply their image indices."""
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
        batch = valid.nonzero().flatten() if image_indices is None else image_indices[valid]
        idx = (batch,a,y,x)
        obj[idx] = 1
        p = pred[idx]
        extra = 5*(F.mse_loss(p[:,:2].sigmoid(),xy.frac()) +
                   F.smooth_l1_loss(p[:,2:4],(wh/anchors[a]).log()))
        extra += F.cross_entropy(p[:,5:],targets[valid,4].long(), label_smoothing=.04)
    conf = F.binary_cross_entropy_with_logits(pred[...,4],obj,reduction="none")
    return extra + (conf*torch.where(obj.bool(),2.,.1)).sum()/len(pred)


def decode(p, threshold, *, legacy=False):
    n = p.size(1)
    grid = torch.arange(n,device=p.device)
    xy = (torch.stack(torch.meshgrid(grid,grid,indexing="xy"),-1)+p[...,:2].sigmoid())/n
    wh = p[...,2:4].clamp(-6,6).exp()*ANCHORS.to(p)[:,None,None]
    prob,cls = p[...,5:].softmax(-1).max(-1)
    scores = prob*p[...,4].sigmoid()
    mask = scores >= threshold
    boxes = box_convert(torch.cat((xy,wh),-1)[mask],"cxcywh","xyxy").clamp(0,1)
    scores,cls = scores[mask],cls[mask]
    keep = batched_nms(boxes,scores,cls,.45) if legacy else nms(boxes,scores,.3)
    return boxes[keep],scores[keep],cls[keep]


@torch.inference_mode()
def evaluate(model, sensor, threshold):
    from itertools import batched
    total = torch.zeros(len(CLASSES), 3, dtype=torch.long)
    device = next(model.parameters()).device
    for batch in batched(samples(sensor,None,60,True), 8):
        images, targets = map(torch.stack, zip(*batch))
        for pred, target in zip(model(images.to(device)), targets):
            total += counts(decode(pred, threshold), target, CLASSES)
    print(sensor, threshold, "TP FP FN")
    report(total, CLASSES)


def inference_model(checkpoint, device):
    """Fuse adjacent Conv/BN pairs only after loading trained running statistics."""
    model = Detector().eval()
    model.load_state_dict(checkpoint["state"])
    for block in list(model.modules()):
        if isinstance(block, nn.Sequential):
            for i in range(len(block)-1):
                if isinstance(block[i], nn.Conv2d) and isinstance(block[i+1], nn.BatchNorm2d):
                    block[i] = nn.utils.fuse_conv_bn_eval(block[i], block[i+1])
                    block[i+1] = nn.Identity()
    return model.to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def predictions(model, frame, sensor, threshold):
    x = transform(frame, SIZES[sensor])[None].to(
        device=next(model.parameters()).device, memory_format=torch.channels_last)
    boxes, conf, cls = decode(model(x)[0], threshold)
    h, w = frame.shape[:2]
    pixels = (boxes.cpu() * torch.tensor([w,h,w,h])).int().tolist()
    return [dict(xyxy=box, score=score, label=CLASSES[c])
            for box, score, c in zip(pixels, conf.tolist(), cls.tolist())]


def detect(model, frame, sensor, threshold, tracker=None, index=0):
    frame = render_ir(frame)
    items = predictions(model, frame, sensor, threshold)
    if tracker is not None:
        tracker.annotate(index, items)
    draw(frame, items)
    return frame


def train(args, device, *, model=None, lr=.001):
    from itertools import batched
    from aerial.training_display import Progress, log
    if model is None:
        model = Detector(pretrained=True)
    model.to(device)
    model.encoder.eval()
    optimizer = torch.optim.AdamW(model.head.parameters(),lr=lr)
    def encode(validation):
        log("Caching validation features" if validation else "Caching training features")
        # Frozen features fit in memory for sparse sampling on CPU.
        data = samples(args.sensor,args.limit,60 if validation else args.stride,validation)
        for batch in batched(data,8):
            images,targets = (torch.stack(t) for t in zip(*batch))
            features = model.encoder(images.to(device)).half().cpu()
            yield from zip(features,targets)

    training = list(encode(False))
    validation = list(encode(True))
    if not training or not validation:
        raise ValueError("No usable clips in a split. Increase --limit.")
    best = -1
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=lr/10)
    for epoch in range(args.epochs):
        log(f"{args.sensor}  |  Epoch {epoch+1:02}/{args.epochs:02}", "1;36")
        totals = threshold_tables(CLASSES)
        random.shuffle(training)
        for train_mode, data in [(True,training),(False,validation)]:
            model.head.train(train_mode)
            total = 0
            done = 0
            progress = Progress("Train" if train_mode else "Validate", len(data))
            with torch.set_grad_enabled(train_mode):
                for batch in batched(data,16):
                    features,targets = (torch.stack(t).to(device) for t in zip(*batch))
                    pred = model.predict_features(features.float())
                    value = loss(pred,targets)
                    if not value.isfinite():
                        raise ValueError("Nonfinite loss")
                    if train_mode:
                        optimizer.zero_grad()
                        value.backward()
                        optimizer.step()
                    else:
                        for raw, target in zip(pred.cpu(), targets.cpu()):
                            accumulate(totals, decode(raw, min(THRESHOLDS)), target, CLASSES)
                    total += value.item()*len(batch)
                    done += len(batch)
                    progress.update(done, total/done)
        scheduler.step()
        threshold, table = max(totals.items(), key=lambda item: macro_f1(item[1]))
        macro = macro_f1(table)
        log(f"Validation macro F1 {macro:.2%}  |  Threshold {threshold:.2f}")
        if macro > best:
            best = macro
            report(table, CLASSES)
            temp = args.weights.with_name(args.weights.name + ".tmp")
            with temp.open("xb") as stream:
                torch.save(dict(sensor=args.sensor, state=model.state_dict(),
                                threshold=threshold, epoch=epoch+1, macro_f1=macro), stream)
            temp.replace(args.weights)
            log(f"Saved best model  {args.weights}", "1;32")


def predict(args, device):
    checkpoint = torch.load(args.weights,map_location="cpu",weights_only=True)
    model = inference_model(checkpoint, device)
    if args.threshold is None:
        args.threshold = checkpoint.get("threshold", .3)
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
    from aerial.tracking import ReviewIDs
    tracker = ReviewIDs()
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
            frame = detect(model,frame,checkpoint["sensor"],args.threshold,tracker,count)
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
    training.add_argument("--stride",type=int,default=30)
    training.add_argument("--limit",type=int,help="clips per class")
    prediction = commands.add_parser("predict")
    prediction.add_argument("video",type=Path)
    prediction.add_argument("--output",type=Path,help="Save annotated video")
    prediction.add_argument("--show",action="store_true",help="Preview while saving (automatic without --output)")
    prediction.add_argument("--threshold",type=float)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--threshold",type=float)
    training.add_argument("--weights", type=Path, help="Optional output link for this version")
    training.add_argument("--fresh", action="store_true", help="Rebuild the head from the pretrained encoder")
    for command in (prediction,evaluation):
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
        from aerial.versions import Version, check_alias, latest
        alias = args.weights
        check_alias(alias)
        source = RUN / "mobilenet.pth" if args.fresh else latest(args.sensor)
        model = Detector(pretrained=args.fresh)
        if not args.fresh:
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)
            if checkpoint["sensor"] != args.sensor:
                parser.error(f"Wrong sensor in {source}")
            model.load_state_dict(checkpoint["state"])
        lr = .001 if args.fresh else .0001
        version = Version("video", {args.sensor: source}, dict(
            epochs=args.epochs, stride=args.stride, limit=args.limit, fresh=args.fresh,
            lr=lr, batch_size=16, seed=42))
        args.weights = version.path(args.sensor)
        train(args, device, model=model, lr=lr)
        version.publish({args.sensor: alias})
    else:
        predict(args,device)
