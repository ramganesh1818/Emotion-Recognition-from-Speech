"""Predict a label from a WAV using exported weights. No PyTorch needed."""
import argparse
import json
from pathlib import Path
import numpy as np
from speech import features, read_audio

ROOT = Path(__file__).resolve().parent


def predict(x, model):
    normalized = ((x - np.array(model['mean'])[:, None]) / np.array(model['std'])[:, None]).clip(-5, 5)
    votes = []
    for layers in model['models']:
        h = normalized
        for layer in layers[:-1]:
            frames = np.lib.stride_tricks.sliding_window_view(np.pad(h, ((0, 0), (2, 2))), 5, axis=1)
            h = np.einsum('oik,itk->ot', layer['w'], frames) + np.array(layer['b'])[:, None]
            h = np.maximum(0, h.reshape(len(h), -1, 2).max(axis=2))
        pooled = np.concatenate([h.mean(axis=1), h.std(axis=1)])
        z = np.array(layers[-1]['w']) @ pooled + layers[-1]['b']
        p = np.exp(z-z.max())
        votes.append(p/p.sum())
    return np.mean(votes, axis=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT/'results/model.json')
    args = parser.parse_args()
    try:
        model = json.loads(args.model.read_text())
        scores = predict(features(read_audio(args.wav)), model)
        print('Best match:', model['labels'][np.argmax(scores)])
        for name, score in zip(model['labels'], scores):
            print(f'{name:6s} {score:.1%}')
    except (OSError, ValueError) as error:
        parser.error(str(error))
