import subprocess, os

vids = {
    '098244': r'C:\AI_Projektit\Kaitafilmi korjaus\internet_archive\098244.mp4',
    'Oregon': r'C:\AI_Projektit\Kaitafilmi korjaus\internet_archive\6326_HM_West_Coast_1968_Vacation_to_Oregon.mp4',
    'Baby': r'C:\AI_Projektit\Kaitafilmi korjaus\internet_archive\HMBabyPictures10382_10382.mp4',
    'Michigan': r'C:\AI_Projektit\Kaitafilmi korjaus\internet_archive\HMMichiganFamily98594_98594.mp4',
}
exe = r'C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\Super8Fixer\Super8Fixer.exe'
for name, vid in vids.items():
    bin_path = vid.replace('.mp4', '.s8analysis.bin')
    if os.path.exists(bin_path):
        os.remove(bin_path)
    result = subprocess.run([exe, 'repair', vid, '--analyze-only', '--no-crop', '--no-dust'],
                            capture_output=True, text=True, timeout=600)
    for line in result.stdout.split('\n'):
        s = line.strip()
        if 'Found' in s:
            # "Found 7 runs ...; repairing 5 runs (40 frames)."
            print(f'{name}: {s}')
