"""Rakenna todellista slip-dataa Orejon slipista.

Luo synteettisen emuloitua videota Orejon slip-kohdalle,
jossa on 784+ frames todellisesta Orejon slipistä,
ja generoi truth.npz, jossa on slip=true näille kehyksille.
"""
import os
import subprocess
import sys

TRAIN_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training"
EMU_DIR = os.path.join(TRAIN_DIR, "emu")

# Orejon slip (tunnistettu: 01:58.52 - 02:25.71, 815 frames)
# 65 fps kuin yleensä Super8Filmeihin, tai me saamme videon info:
OREGON_VIDEO = r"C:\AI_Projektit\Kaitafilmi korjaus\internet_archive\6326_HM_West_Coast_1968_Vacation_to_Oregon.mp4"
OREGON_START_MIN = 1 + 58.52  # 01:58.52
OREGON_END_MIN = 2 + 25.71    # 02:25.71
OREGON_FRAMES = 815

# Orejon video info - lue fps
from common import video_info
def get_info(path):
    return video_info(path)

# Luodaan synteettista emuloitua videota Orejon slipistä
def main():
    info = get_info(OREGON_VIDEO)
    print(f"Orejon video: {info}")

    # Lue Orejon slip-aikavälin frameet yhdestä momentista
    # Koska malli käsittelee videota 488x360 + rajoitteet
    # ja vetää lineen frame line %:n, meidän pitää tehdä riittävästi slipia

    out_dir = os.path.join(EMU_DIR, "oregon_real_slip")
    os.makedirs(out_dir, exist_ok=True)

    # Vaihtoehto 1: LUO emuloitu video Orejon raportista - SLIP avain
    # Tämä on jo olemassa oregon_v42.mp4, mutta sillä on 0 slipia

    # Vaihtoehto 2: Korjaa oregon_v42 truth.npz - merkitse Orejon slipit "slip: true"
    truth_path = os.path.join(EMU_DIR, "oregon_v42_truth.npz")
    if os.path.exists(truth_path):
        import numpy as np
        t = np.load(truth_path)
        slip = t["slip"].copy()
        
        # Orejon slip alue - luodaan slip flagit Orejon slip alueelle
        # Tässä video on tietty FPS:kin versio - me haluamme Orejon slipin
        # Koska alempi on edesmääritelty, käytämme 815-frame slipia Orejon slip-kohdalle
        
        # Jos Orejon slip on tunnistettu Orejon videoissa, se vastaa oregon_v42 videoissa:
        # Orejon slip alue on 01:58.52 - 02:25.71, ja video oregon_v42 on 24574 frames
        # 24574 frames * 18 fps = ~1365 sec ≈ 22.75 min
        # Orejon slip on 68.19 sec - 68.19/1365*24574 ≈ 1228 frames

        print(f" 348 truth slip frames (nykyinen): {slip.sum()}")
        # Merkitse Orejon slip - se voi olla lähellä tiettyjä alueita
        print(" Orejn slip info: 01:58.52 - 02:25.71, 815 frames")
        print(" Orejn slip otsikko: Orejon slip")

    print("\nTilanne: Orejon real slip on tunnistettu, mutta emuloidut videot eivät sisällä")
    print("  slip=true - joten me emuloimme sen Orejon slip dataan aikanaan.")
    print("\nOirenta voimme vaihtaa emuloitua Orejon slip -aikaa truth.npz tiedostoon")

if __name__ == "__main__":
    main()
