import numpy as np
t = np.load(r'C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training\emu\emu_fixed_098244_truth.npz')
kind = t['kind']
vals, counts = np.unique(kind, return_counts=True)
print('kind jakauma:', dict(zip(vals.tolist(), counts.tolist())))
print('slip>0:', int((kind > 0).sum()), 'kehystä')
print('P =', int(t['P']), 'H =', int(t['H']), 'line =', int(t['line']))

# Sama logiikka kuin train_emulated.py
rr = t['line_row']
H = int(t['H'])
real = np.flatnonzero((kind > 0) & (rr > 30) & (rr < H - 30))
print('koulutukseen kelpaavia slip-kehyksiä (rr edge-sisällä):', len(real))
