"""Compose the final 10-hour training report from the phase outputs."""
import datetime
import json
import os

root = r"C:\AI_Projektit\Kaitafilmi korjaus"
ev = json.load(open(os.path.join(root, "arviointi_tulokset.json"), encoding="utf-8"))
reg = json.load(open(os.path.join(root, "regressio_tulokset.json"), encoding="utf-8"))
best = open(os.path.join(root, "valittu_malli.txt"), encoding="utf-8-sig").read().strip()
onnx = open(os.path.join(root, "valittu_malli_onnx.txt"), encoding="utf-8-sig").read().strip()

L = ["# 10 h koulutuksen loppuraportti", "",
     f"*Luotu: {datetime.datetime.now():%Y-%m-%d %H:%M}*", "",
     "## Valittu malli", "",
     f"- PyTorch: `{best}`",
     f"- ONNX: `{onnx}`",
     "- Koulutusdata: ainoastaan julkinen 8 mm -aineisto + synteettiset liukumat, jotka on piirretty kaitafilmin **tekstiraportin** (ei kuvan) perusteella. Yksityistä kaitafilmiä ei käytetty.", "",
     "## Arviointi (pidetty aineisto)", "",
     "| Video | Malli | TP | FP | FN | Precision | Recall | F1 |",
     "|---|---|---:|---:|---:|---:|---:|---:|"]
for k, v in ev.items():
    video, model = k.split("|", 1)
    L.append(f"| {video} | {model} | {v['TP']} | {v['FP']} | {v['FN']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
L += ["", "## Regressio", "", f"- Testivideo: `{reg['video']}`", ""]
for key in ("old_model", "new_model"):
    L.append(f"### {key} (exit {reg[key]['exit']})")
    L.append("")
    for ln in reg[key]["lines"]:
        L.append("- " + ln)
    L.append("")
L += ["## Seuraavat askeleet", "",
      "- Malli on erillisenä ONNX-tiedostona; sovelluksen oletusmallia ei muutettu.",
      "- Vaihda oletusmalli vasta käyttäjän luvalla ja tee sen jälkeen käytännön testi omalla ajolla.",
      "- Älä commitoi tai julkaise ilman lupaa.", ""]

out = os.path.join(root, "KOULUTUS_10H_RAPORTTI.md")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("Written:", out)
