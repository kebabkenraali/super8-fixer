"""Vertaa oletus- ja personalmallien suorituskykyä samalla materiaalilla."""
import subprocess
import os
import shutil

vid = r"C:\AI_Projektit\Kaitafilmi korjaus\internet_archive\098244.mp4"
MODELS_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\Super8Fixer\models"
ROOT_MODELS_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models"

def run_test(label, model_to_activate):
    active = os.path.join(MODELS_DIR, "slip_classifier_personal.onnx")
    backup = active + ".bak"
    
    if os.path.exists(active):
        os.rename(active, backup)
    
    # Copy model to personal name
    src = os.path.join(ROOT_MODELS_DIR, model_to_activate)
    shutil.copy(src, active)
    
    print(f"\n=== {label} ===")
    result = subprocess.run([
        r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\Super8Fixer\Super8Fixer.exe",
        "repair", vid, "--analyze-only", "--no-crop", "--no-dust"
    ], capture_output=True, text=True, timeout=600)
    
    for line in result.stdout.split("\n"):
        line = line.strip()
        if "Found" in line or "repairing" in line or "Slip classifier model" in line:
            print(f"  {line}")
    
    # Restore
    if os.path.exists(backup):
        os.rename(backup, active)

if __name__ == "__main__":
    run_test("OLETUS malli (slip_classifier.onnx)", "slip_classifier.onnx")
    run_test("PERSONAL malli (slip_classifier_personal.onnx)", "slip_classifier_personal.onnx")
