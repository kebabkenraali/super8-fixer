"""Kouluta malli uudella emuloidulla tiedolla."""
import subprocess
import os
import sys

TRAIN_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training"
EMU_DIR = os.path.join(TRAIN_DIR, "emu")

def main():
    # Kerää kaikki emuloidut videoot -Rekursiivisesti
    # Alkuperäiset + Oregon v42/v123/v456
    emu_dirs = [d for d in os.listdir(EMU_DIR) if d.startswith("oregon") and os.path.isdir(os.path.join(EMU_DIR, d))]
    
    print(f"Emuloitu hakemistot: {emu_dirs}")
    
    # Vaihe 1: Emuloitu datat
    emulated = [os.path.join(EMU_DIR, d) for d in emu_dirs if os.path.exists(os.path.join(EMU_DIR, d, "oregon_1968_like.mp4")) or
                os.path.exists(os.path.join(EMU_DIR, d, "oregon_v42.mp4")) or
                os.path.exists(os.path.join(EMU_DIR, d, "oregon_v123.mp4")) or
                os.path.exists(os.path.join(EMU_DIR, d, "oregon_v456.mp4"))]
    
    print(f"Emuloitu videot: {emulated}")
    
    # Kouluta - lataa edellinen personalmalli lähtökohdaksi
    out_pt = os.path.join(TRAIN_DIR, "slip_classifier_ft3.pt")
    start_from = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models\slip_classifier.pt"
    
    print(f"\nKoulutetaan {len(emulated)} emuloidulla datalla...")
    cmd = [sys.executable, os.path.join(TRAIN_DIR, "train_emulated.py")] + emulated + [
        "-o", out_pt,
        "--start-from", start_from,
        "--steps", "1500",
        "--lr", "3e-4",
        "--negatives"] + [os.path.join(EMU_DIR, "public_verified", "e1.mp4"),
                          os.path.join(EMU_DIR, "public_verified", "e2.mp4"),
                          os.path.join(EMU_DIR, "public_verified", "e3.mp4")]
    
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
    
    print("\nKoulutusprosessi päättynyt.")

if __name__ == "__main__":
    main()
