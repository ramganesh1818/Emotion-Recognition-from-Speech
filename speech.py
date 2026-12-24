"""Signal processing shared by training and command-line prediction."""
import math
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE, SIZE, HOP, STEPS = 16000, 512, 160, 128
LABELS = ('Happy', 'Sad', 'Angry')
# 40 triangular filters on a Mel scale. DCT-II produces 20 cepstral coefficients.
hz = 700 * (np.exp(np.linspace(np.log1p(60/700), np.log1p(7400/700), 42)) - 1)
bins = np.arange(257) * RATE / SIZE
MEL = np.array([np.maximum(0, np.minimum((bins-l)/(m-l), (h-bins)/(h-m)))
                for l, m, h in zip(hz, hz[1:], hz[2:])])
DCT = np.cos(np.pi/40 * np.outer(np.arange(20), np.arange(40)+.5)) * np.sqrt(2/40)
DCT[0] /= np.sqrt(2)
WINDOW = np.hanning(SIZE)


def read_audio(path):
    rate, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128
    elif x.dtype.kind == 'i':
        x = x.astype(float) / (2**(8*x.itemsize - 1))
    else:
        x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != RATE:
        g = math.gcd(RATE, rate)
        x = resample_poly(x, RATE//g, rate//g)
    return x


def features(x):
    """Turn a mono, 16 kHz waveform into 25 channels over 128 time steps."""
    if not (.6 * RATE <= len(x) <= 12 * RATE) or not np.isfinite(x).all():
        raise ValueError('Use a 0.6 to 12 second speech clip.')
    x = x - x.mean()
    peak = np.max(np.abs(x))
    if peak < .0005:
        raise ValueError('Audio is too quiet. Speak closer to the microphone.')
    x = x / peak
    frames = np.lib.stride_tricks.sliding_window_view(x, SIZE)[::HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(rms > .04*rms.max())
    if len(active) < 25:
        raise ValueError('Too little speech. Try a full sentence.')
    sl = slice(max(0, active[0]-6), active[-1]+7)
    frames, rms = frames[sl], rms[sl]
    power = np.abs(np.fft.rfft(frames * WINDOW))**2
    mfcc = np.log(power @ MEL.T + 1e-8) @ DCT.T

    # Autocorrelation estimates periodicity and pitch. Compare plausible lags only.
    ac = np.fft.irfft(power)
    ac /= ac[:, :1] + 1e-8
    peaks = (ac[:, 29:221] > ac[:, 28:220]) & (ac[:, 29:221] >= ac[:, 30:222])
    lag = np.argmax(np.where(peaks, ac[:, 29:221], -1), axis=1)+29
    strength = np.maximum(0, ac[np.arange(len(frames)), lag])
    pitch = np.where(strength > .28, np.log(RATE/lag/180), 0)
    zcr = np.mean(np.diff(frames >= 0, axis=1), axis=1)
    centroid = (power @ bins) / (power.sum(axis=1)+1e-8)
    all_features = np.column_stack((mfcc, np.log(rms+.0001), zcr, centroid, strength, pitch))
    # Stretch or compress the active frames to a fixed length.
    pos = np.linspace(0, len(frames)-1, STEPS)
    lo = pos.astype(int)
    weight = (pos-lo)[:, None]
    result = (1-weight)*all_features[lo] + weight*all_features[np.minimum(lo+1, len(frames)-1)]
    return result.T.astype(np.float32)


def load_dataset(folder):
    paths = sorted(folder.glob('Actor_*/03-01-0[345]-*.wav'))
    if len(paths) != 576 or len(set(p.name for p in paths)) != 576:
        raise ValueError('Expected 576 distinct recordings in data/Actor_XX. Extract the full ZIP.')
    labels = np.array([int(p.stem.split('-')[2])-3 for p in paths])
    speakers = np.array([int(p.stem.split('-')[-1]) for p in paths])
    if not all(np.sum((speakers == a) & (labels == k)) == 8
               for a in range(1, 25) for k in range(3)):
        raise ValueError('Expected eight recordings per label per actor.')
    signals = np.stack([features(read_audio(p)) for p in paths])
    return signals, labels, speakers, paths
