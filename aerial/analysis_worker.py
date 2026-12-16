"""Optional inference. Import torch only when a checkpoint is requested."""
from pathlib import Path

from aerial.overlay import draw
from aerial.infrared import render_ir
from aerial.tracking import ReviewIDs


class Analysis:
    def __init__(self, path, device):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        import torch
        from detector import inference_model, SIZES
        torch.set_num_threads(4)
        self.device = 'cuda' if device != 'cpu' and torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.path = Path(path)
        self.epoch = checkpoint.get("epoch")
        self.sensor = checkpoint['sensor']
        if self.sensor not in SIZES:
            raise ValueError("Unknown sensor")
        self.threshold = checkpoint.get("threshold", .3)
        self.model = inference_model(checkpoint, 'cpu')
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
        from detector import predictions
        seq, stamp, index, frame = packet
        frame = render_ir(frame)
        try:
            items = predictions(self.model, frame, self.sensor, self.threshold)
        except torch.cuda.OutOfMemoryError:
            if self.device == 'cpu':
                raise
            self.cpu()
            items = predictions(self.model, frame, self.sensor, self.threshold)
        if live:
            rows = [{"frame": index, "box": item["xyxy"], "score": item["score"],
                     "class": item["label"]} for item in items]
        else:
            rows = (review_ids or self.ids).annotate(index, items)
        image = frame.copy()
        draw(image, items)
        return seq, stamp, index, image, rows
