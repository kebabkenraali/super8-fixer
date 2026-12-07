"""Kouluta malli oregon_v42-emuloiduilla datalla."""
import subprocess
import os
import sys

TRAIN_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training"
EMU_DIR = os.path.join(TRAIN_DIR, "emu")

def main():
    emulated = [os.path.join(EMU_DIR, "oregon_v42")]  # emulate_from_report luo tiedostot ilman .mp4 extensionia
    
    print(f"Emuloitu videot: {emulated}")
    
    out_pt = os.path.join(TRAIN_DIR, "slip_classifier_ft3.pt")
    start_from = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models\slip_classifier.pt"
    
    negatives = [os.path.join(EMU_DIR, "public_verified", f"e{i}.mp4") for i in range(1, 4)]
    
    cmd = [sys.executable, os.path.join(TRAIN_DIR, "train_emulated.py")] + emulated + [
        "-o", out_pt,
        "--start-from", start_from,
        "--steps", "1500",
        "--lr", "3e-4",
        "--negatives"] + negatives
    
    print(f"Komento: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if result.returncode != 0:
        print(f"ERROR: {result.stderr[-500:]}")
    else:
        print(result.stdout[-500:])
    
    # Export ONNX
    if result.returncode == 0 and os.path.exists(out_pt):
        print("\nExportataan ONNX...")
        export_cmd = [sys.executable, os.path.join(TRAIN_DIR, "export_onnx.py"),
                      out_pt, r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models",
                      "--name", "slip_classifier_personal.onnx"]
        result = subprocess.run(export_cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            print(f"Export ERROR: {result.stderr[-200:]}")
        else:
            print(result.stdout[-100:])
    
    # Kopioi Super8Fixer-kansioon
    if result.returncode == 0:
        target = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\Super8Fixer\models\slip_classifier_personal.onnx"
        source = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models\slip_classifier_personal.onnx"
        if os.path.exists(source):
            subprocess.run(["cmd", "/c", f'copy "{source}" "{target}"'], check=True)
            print(f"Kopioitu: {target}")
    
    print("\nKoulutusprosessi päättynyt.")

if __name__ == "__main__":
    main()
