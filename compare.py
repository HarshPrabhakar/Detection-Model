"""Compare saved checkpoints using both original and merged postprocessing."""
import argparse
from itertools import batched

import torch

from detector import CLASSES, RUN, SIZES, decode, inference_model, samples
from aerial.metrics import THRESHOLDS, accumulate, counts, macro_f1, report, threshold_tables


@torch.inference_mode()
def compare(sensor):
    methods = {}
    totals = {}
    legacy = {}
    for name in ("original", "upgraded", "merged"):
        path = RUN/name/f"{sensor}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["sensor"] != sensor:
            raise ValueError(f"Wrong sensor in {path}")
        model = inference_model(checkpoint, "cpu")
        if methods:
            # Both projects have the same architecture. Only share identical encoders.
            for key, value in model.encoder.state_dict().items():
                if not torch.equal(value, encoder.state_dict()[key]):
                    raise ValueError(f"Different encoder in {path}")
        else:
            encoder = model.encoder
        methods[name] = (model, checkpoint.get("threshold", .3))
        totals[name] = threshold_tables(CLASSES)
        legacy[name] = torch.zeros(len(CLASSES), 3, dtype=torch.long)
    n = 0
    for batch in batched(samples(sensor, None, 60, True), 8):
        images, targets = map(torch.stack, zip(*batch))
        n += len(batch)
        features = encoder(images.contiguous(memory_format=torch.channels_last))
        for name, (model, _) in methods.items():
            for pred, target in zip(model.predict_features(features), targets):
                legacy[name] += counts(decode(pred, .3, legacy=True), target, CLASSES)
                accumulate(totals[name], decode(pred, min(THRESHOLDS)), target, CLASSES)
    for name, (_, default) in methods.items():
        tables = totals[name]
        print(sensor, n, name, "original decoder @ .30")
        report(legacy[name], CLASSES)
        best = max(tables, key=lambda t: macro_f1(tables[t]))
        for t in dict.fromkeys([default, best]):
            print(sensor, n, name, "merged decoder @", t, "best" if t == best else "")
            report(tables[t], CLASSES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor", choices=SIZES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for sensor in ([args.sensor] if args.sensor else SIZES):
        compare(sensor)
