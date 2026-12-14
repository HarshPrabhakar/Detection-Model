"""Optional inference. Import torch only when a checkpoint is requested."""
from pathlib import Path

import cv2


class ReviewIDs:
    """One-to-one same-class overlap matching between reviewed file frames."""
    def __init__(self):
        self.previous = {}
        self.number = 0
        self.index = -1

    def assign(self, index, rows):
        if index <= self.index or index - self.index > 10:
            self.previous.clear()
        current = {}
        for row in rows:
            x,y,r,b = row['box']
            best, match = .3, None
            for key, old in self.previous.items():
                if row['class'] != old['class']:
                    continue
                u,v,s,t = old['box']
                inter = max(0,min(r,s)-max(x,u))*max(0,min(b,t)-max(y,v))
                overlap = inter / max(1, (r-x)*(b-y)+(s-u)*(t-v)-inter)
                if overlap > best:
                    best, match = overlap, key
            if match is None:
                self.number += 1
                match = self.number
            else:
                del self.previous[match]
            row['id'] = match
            current[match] = row
        self.index, self.previous = index, current


class Analysis:
    def __init__(self, path, device):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        import torch
        from detector import Detector, SIZES
        torch.set_num_threads(4)
        self.device = 'cuda' if device != 'cpu' and torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.sensor = checkpoint['sensor']
        self.size = SIZES[self.sensor]
        self.model = Detector()
        self.model.load_state_dict(checkpoint['state'])
        self.model.eval()
        self.ids = ReviewIDs()
        try:
            self.model.to(self.device)
        except torch.cuda.OutOfMemoryError:
            self.cpu()

    def cpu(self):
        self.device = 'cpu'
        self.model.cpu()

    def process(self, packet, live, review_ids=None):
        import torch
        from detector import CLASSES, decode, transform
        seq, stamp, index, frame = packet
        with torch.inference_mode():
            try:
                x = transform(frame,self.size)[None].to(self.device)
                boxes, scores, classes = decode(self.model(x)[0], .3)
            except torch.cuda.OutOfMemoryError:
                if self.device == 'cpu':
                    raise
                self.cpu()
                return self.process(packet, live, review_ids)
        h,w = frame.shape[:2]
        pixels = (boxes.cpu()*torch.tensor([w,h,w,h])).int().tolist()
        rows = [dict(frame=index, box=box, score=score, **{'class':CLASSES[c]})
                for box,score,c in zip(pixels,scores.tolist(),classes.tolist())]
        if not live:
            (review_ids or self.ids).assign(index, rows)
        image = frame.copy()
        for row in rows:
            x,y,r,b = row['box']
            label = f"{row['class']} {row['score']:.1%}"
            if not live:
                label += f"  #{row['id']}"
            cv2.rectangle(image,(x,y),(r,b),(76,225,173),2)
            (width,height),base = cv2.getTextSize(label,0,.55,1)
            left = max(0,min(x,w-width-12))
            top = y-height-base-10 if y >= height+base+10 else min(b,h-height-base-10)
            cv2.rectangle(image,(left,top),(left+width+12,top+height+base+8),(76,225,173),-1)
            cv2.putText(image,label,(left+6,top+height+4),0,.55,(16,28,24),1,cv2.LINE_AA)
        return seq,stamp,index,image,rows
