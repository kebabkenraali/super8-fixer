"""Regression check: run analyze-only with the old model and with a candidate model.

The candidate is installed temporarily as slip_classifier_personal.onnx (with a backup),
so the shipped default model is never modified. Everything is restored in a finally block.

Usage: python regression_check.py out.json path\\to\\slip_classifier_kf_v2.onnx
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

ROOT = r"C:\AI_Projektit\Kaitafilmi korjaus"
APP = os.path.join(ROOT, "super8-fixer", "Super8Fixer")
EXE = os.path.join(APP, "Super8Fixer.exe")
MODELS = os.path.join(APP, "models")
VIDEO = os.path.join(ROOT, "internet_archive", "098244.mp4")
ACTIVE = os.path.join(MODELS, "slip_classifier_personal.onnx")
ACTIVE_JSON = os.path.join(MODELS, "slip_classifier_personal.json")


def analyze():
    r = subprocess.run([EXE, "repair", VIDEO, "--analyze-only", "--no-crop", "--no-dust"],
                       capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in r.stdout.splitlines()
             if any(k in ln for k in ("Found", "repairing", "Slip classifier", "slip runs"))]
    return {"exit": r.returncode, "lines": lines[:40], "stderr": r.stderr[-500:]}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, candidate = sys.argv[1], sys.argv[2]
    result = {"video": VIDEO, "candidate": candidate}
    backup = ACTIVE + ".regression.bak"
    backup_json = ACTIVE_JSON + ".regression.bak"
    had_active, had_json = os.path.exists(ACTIVE), os.path.exists(ACTIVE_JSON)
    try:
        result["old_model"] = analyze()
        if had_active:
            shutil.copy2(ACTIVE, backup)
        if had_json:
            shutil.copy2(ACTIVE_JSON, backup_json)
        shutil.copy2(candidate, ACTIVE)
        cand_json = os.path.splitext(candidate)[0] + ".json"
        if os.path.exists(cand_json):
            shutil.copy2(cand_json, ACTIVE_JSON)
        result["new_model"] = analyze()
    finally:
        if os.path.exists(backup):
            shutil.copy2(backup, ACTIVE)
            os.remove(backup)
        elif not had_active and os.path.exists(ACTIVE):
            os.remove(ACTIVE)
        if os.path.exists(backup_json):
            shutil.copy2(backup_json, ACTIVE_JSON)
            os.remove(backup_json)
        elif not had_json and os.path.exists(ACTIVE_JSON):
            os.remove(ACTIVE_JSON)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Written:", out)
    for k in ("old_model", "new_model"):
        print("\n==", k, "==")
        for ln in result[k]["lines"]:
            print(" ", ln)


if __name__ == "__main__":
    main()
