"""Luo lisää emuloitua treenidataa Oregonin raportista."""
import subprocess
import os
import sys

TRAIN_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training"
EMU_DIR = os.path.join(TRAIN_DIR, "emu")
IA_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\internet_archive"
ROOT_MODELS = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models"
PUBLIC_VIDEOS = [os.path.join(EMU_DIR, "public_verified", "e1.mp4"),
                 os.path.join(EMU_DIR, "public_verified", "e2.mp4"),
                 os.path.join(EMU_DIR, "public_verified", "e3.mp4")]

def run_emulation(report, out_dir, seed):
    print(f"Emuloidaan: {os.path.basename(report)} -> {out_dir} (seed={seed})")
    cmd = [sys.executable, os.path.join(TRAIN_DIR, "emulate_from_report.py"),
           "--report", report,
           "--videos"] + PUBLIC_VIDEOS + [
           "-o", os.path.join(EMU_DIR, out_dir),
           "--seed", str(seed)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr[-200:]}")
    else:
        print("  Valmis")
    return result.returncode

def main():
    oregon_report = os.path.join(IA_DIR, "6326_HM_West_Coast_1968_Vacation_to_Oregon_repair_report.txt")
    
    # Luodaan 2-3 uutta versioa Oregonin raportista eri siemenillä
    for seed in [42, 123, 456]:
        out_dir = f"oregon_v{seed}"
        run_emulation(oregon_report, out_dir, seed)
    
    #098810 ja 098811 - raporteista voi olla hyödyllistä mittadataa
    # Even without repairs, these add normal frame variety
    
    print("\nEmuloitu treenidatan laajennus valmis.")

if __name__ == "__main__":
    main()
