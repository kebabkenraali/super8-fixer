"""Pick the model with the best mean F1 from evaluate_models.py output."""
import json
import os
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
paths = sys.argv[2:]
agg = {os.path.basename(p): [] for p in paths}
for k, v in d.items():
    label = k.split("|", 1)[1]
    if label in agg:
        agg[label].append(v["f1"])
best = max(agg, key=lambda k: sum(agg[k]) / len(agg[k]) if agg[k] else -1)
for p in paths:
    if os.path.basename(p) == best:
        print(p)
        break
