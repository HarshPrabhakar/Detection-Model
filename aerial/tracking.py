"""Short-term, class-specific tracking for recorded video review."""
from dataclasses import dataclass
from math import hypot, log, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment


def geometry(row):
    x, y, r, b = row["box"]
    return (x+r)/2, (y+b)/2, max(1, r-x), max(1, b-y)


@dataclass
class Track:
    label: str
    frame: int
    x: float
    y: float
    width: float
    height: float
    vx: float = 0
    vy: float = 0
    hits: int = 1

    def cost(self, index, row):
        if self.label != row["class"]:
            return np.inf
        x, y, w, h = geometry(row)
        dt = index - self.frame
        scale = max(8, (sqrt(w*h) + sqrt(self.width*self.height))/2)
        size_change = abs(log(w/self.width)) + abs(log(h/self.height))
        if size_change > 2.4:
            return np.inf
        # Limit extrapolation so a camera turn or noisy box cannot send a
        # track across the frame. Allow a stop near its last observation.
        horizon = min(dt, 8)
        dx, dy = x-self.x, y-self.y
        predicted = hypot(dx-self.vx*horizon, dy-self.vy*horizon)
        distance = min(predicted, hypot(dx, dy) + .35*scale) / scale
        radius = 1.65 if self.hits >= 3 else .85
        if distance > min(3, radius + .23*dt):
            return np.inf
        return distance + .35*size_change + .08*(dt-1) + (.25 if self.hits == 1 else 0)

    def update(self, index, row):
        x, y, w, h = geometry(row)
        dt = index - self.frame
        weight = 1 if self.hits == 1 else .5
        self.vx += weight*((x-self.x)/dt - self.vx)
        self.vy += weight*((y-self.y)/dt - self.vy)
        self.x, self.y, self.width, self.height = x, y, w, h
        self.frame = index
        self.hits += 1


class ReviewIDs:
    """Keep unmatched tracks for up to 15 missing source frames."""
    def __init__(self, max_missed=15):
        self.max_missed = max_missed
        self.tracks = {}
        self.number = 0
        self.index = -1

    def assign(self, index, rows):
        if index <= self.index:
            self.tracks.clear()
        self.index = index
        self.tracks = {key: t for key, t in self.tracks.items()
                       if index - t.frame <= self.max_missed + 1}
        if not rows:
            return

        keys = list(self.tracks)
        # Extra columns let each detection start a new track instead of
        # forcing a poor match. Solve all pairs together, independent of scores.
        costs = np.full((len(rows), len(keys) + len(rows)), 3.5)
        for i, row in enumerate(rows):
            for j, key in enumerate(keys):
                costs[i, j] = self.tracks[key].cost(index, row)
        for i, j in zip(*linear_sum_assignment(costs)):
            row = rows[i]
            if j < len(keys):
                key = keys[j]
                self.tracks[key].update(index, row)
            else:
                self.number += 1
                key = self.number
                self.tracks[key] = Track(row["class"], index, *geometry(row))
            row["id"] = key

    def annotate(self, index, items):
        """Add IDs to overlay labels while keeping exported classes unchanged."""
        rows = [{"frame": index, "box": item["xyxy"], "score": item["score"],
                 "class": item["label"]} for item in items]
        self.assign(index, rows)
        for item, row in zip(items, rows):
            item["label"] += f"  #{row['id']}"
        return rows
