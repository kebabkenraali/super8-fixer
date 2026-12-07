"""Testaa molempia malliversioita (oletus + personal) samoilla tiedoilla."""
import numpy as np
import onnxruntime as ort
import subprocess
import os

MODELS_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\models"
EMU_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training\emu"

def load_model(name):
    path = os.path.join(MODELS_DIR, name)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sess

def get_predictions(sess, video_path):
    """Hae mallin ennusteet videosta kaikki kehykset, palauta numpy array."""
    procs = subprocess.Popen([
        "ffmpeg", "-i", video_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    w, h = 488, 360
    predictions = []
    frame_bytes = w * h * 3

    while True:
        buf = procs.stdout.read(frame_bytes)
        if not buf or len(buf) < frame_bytes:
            break
        frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
        # Malli sähköistä tavallista (kuvapaketti 2x1 image window)
        inp = np.zeros((2, h, w, 3), dtype=np.float32)
        inp[0] = frame
        inp[1] = frame
        out = sess.run(None, {"input.1": inp})[0]
        predictions.append(out.flatten())

    procs.stdout.close()
    return np.array(predictions)

def main():
    test_videos = [
        ("ia_098244_like", os.path.join(EMU_DIR, "ia_098244_like.mp4")),
        ("oregon_1968_like", os.path.join(EMU_DIR, "oregon_1968_like.mp4")),
    ]

    models = {
        "oletus": "slip_classifier.onnx",
        "personal": "slip_classifier_personal.onnx",
    }

    for video_name, video_path in test_videos:
        truth = np.load(os.path.join(EMU_DIR, video_name + "_truth.npz"))
        print(f"\n===== {video_name} =====")

        # Lue true slip = line_row (kehys joilla Slip NR, 0 = ei slip)
        slip_truth = truth["slip"].astype(bool)
        line_row_truth = truth["line_row"]

        results = {}
        for name, fname in models.items():
            sess = load_model(fname)
            preds = get_predictions(sess, video_path)
            n = min(len(preds), len(slip_truth))

            # Laske TP, FP, FN (p > 0.5 selkein pulleiksi)
            tp = 0
            fp = 0
            fn = 0
            true_slip_idx = set(np.where(slip_truth[:n])[0])
            for i in range(n):
                predicted = preds[i, 0] if preds.ndim > 1 else preds[i]
                p = float(np.asarray(preds[i]).flatten()[0])
                if p > 0.5:
                    if i in true_slip_idx:
                        tp += 1
                    else:
                        fp += 1
                else:
                    if i in true_slip_idx:
                        fn += 1
            results[name] = {"TP": tp, "FP": fp, "FN": fn, "n": n}
            print(f"  {name}: TP={tp} FP={fp} FN={fn} / {n}")

        # Yhteenveto
        if results:
            print(f"  Yhteenveto:")
            o = results["oletus"]
            p = results["personal"]
            if o["TP"] > 0:
                print(f"    personal on parempi TP-velmissä: {p['TP'] - o['TP']}")

if __name__ == "__main__":
    main()
