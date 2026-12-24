"""Optional. Recreate the 16 kHz subset from the original RAVDESS speech ZIP."""
import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent


def prepare(source, destination):
    pattern = r'03-01-0[345]-0[12]-0[12]-0[12]-(0[1-9]|1[0-9]|2[0-4])\.wav'
    with zipfile.ZipFile(source) as archive:
        paths = {}
        for name in sorted(archive.namelist()):
            base = Path(name).name
            if re.fullmatch(pattern, base) and '__MACOSX' not in name:
                paths.setdefault(base, name)
        if len(paths) != 576:
            raise ValueError(f'Expected 576 distinct selected WAVs, got {len(paths)}')
        for base, name in paths.items():
            rate, audio = wavfile.read(io.BytesIO(archive.read(name)))
            if rate != 48000 or audio.dtype != np.int16:
                raise ValueError('Expected original 48 kHz PCM16 recordings')
            audio = audio.astype(float)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            out = resample_poly(audio, 1, 3)
            folder = destination / ('Actor_' + base[-6:-4])
            folder.mkdir(exist_ok=True, parents=True)
            wavfile.write(folder / base, 16000, np.clip(out.round(), -32768, 32767).astype('<i2'))
    print('Saved 576 mono WAV recordings to', destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--destination', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    prepare(args.archive, args.destination)
