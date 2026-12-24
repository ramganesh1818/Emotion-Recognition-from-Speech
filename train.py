"""Train with disjoint actor groups, evaluate once and rebuild the offline app."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from network import EmotionCNN
from speech import LABELS, load_dataset

ROOT = Path(__file__).resolve().parent


def fit(x, y, train, val, seed, epochs, history):
    torch.manual_seed(seed)
    model = EmotionCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    best_loss = float('inf')
    for epoch in range(1, epochs+1):
        model.train()
        for ids in torch.as_tensor(train)[torch.randperm(len(train))].split(32):
            # Add modest channel offsets and time masks only to training samples.
            batch = x[ids] + .12 * torch.randn(len(ids), 25, 1)
            start = torch.randint(0, 120, (len(ids), 1))
            mask = (torch.arange(128)-start).abs() < 4
            batch.masked_fill_(mask[:, None, :], 0)
            loss = F.cross_entropy(model(batch), y[ids], label_smoothing=.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            logits = model(x[val])
            val_loss = F.cross_entropy(logits, y[val]).item()
            accuracy = (logits.argmax(1)==y[val]).float().mean().item()
            history.append([seed, epoch, val_loss, accuracy])
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = copy.deepcopy(model)
        if epoch % 10 == 0:
            print(f'Seed {seed} | epoch {epoch} | validation accuracy {accuracy:.1%}', flush=True)
    print(f'Using epoch {best_epoch} for seed {seed}', flush=True)
    return best, best_epoch


def metrics(y, probabilities):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, probabilities.argmax(axis=1)), 1)
    precision = cm.diagonal()/cm.sum(axis=0).clip(min=1)
    recall = cm.diagonal()/cm.sum(axis=1).clip(min=1)
    f1 = 2*precision*recall/np.maximum(precision+recall, 1e-12)
    return dict(labels=LABELS, confusion=cm.tolist(), accuracy=float(cm.trace()/cm.sum()),
                macro_f1=float(f1.mean()), precision=precision.tolist(), recall=recall.tolist(),
                f1=f1.tolist(), count=len(y))


def train_model(destination, epochs):
    torch.set_num_threads(2)
    print('Computing MFCCs and voice features for 576 clips...', flush=True)
    X, Y, actors, paths = load_dataset(ROOT/'data')
    train, val, test = [np.flatnonzero(mask) for mask in
                        (actors <= 14, (actors >= 15) & (actors <= 18), actors >= 19)]
    mean = X[train].mean(axis=(0, 2))
    std = X[train].std(axis=(0, 2)).clip(min=1e-6)
    x = torch.from_numpy(((X-mean[:, None])/std[:, None]).clip(-5, 5))
    y = torch.LongTensor(Y)
    history = []
    models, chosen = zip(*(fit(x, y, train, val, seed, epochs, history)
                           for seed in (17, 41, 73)))
    with torch.no_grad():
        def predict(ids):
            return torch.stack([m(x[ids]).softmax(1) for m in models]).mean(0).numpy()
        probs = predict(test)
        report = dict(test=metrics(Y[test], probs), validation=metrics(Y[val], predict(val)),
                      chosen_epochs=chosen, train_actors=list(range(1, 15)),
                      validation_actors=list(range(15, 19)), test_actors=list(range(19, 25)))
    payload = dict(labels=LABELS, mean=mean.tolist(), std=std.tolist(),
                   models=[m.export() for m in models])
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'model.json').write_text(json.dumps(payload, separators=(',', ':')))
    (destination/'metrics.json').write_text(json.dumps(report, indent=2))
    with (destination/'history.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['seed', 'epoch', 'validation_loss', 'validation_accuracy'])
        writer.writerows(history)
    with (destination/'predictions.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['file', 'actor', 'actual', 'prediction', *LABELS])
        for idx, prob in zip(test, probs):
            writer.writerow([paths[idx].name, actors[idx], LABELS[Y[idx]],
                             LABELS[prob.argmax()], *prob])
    print('Test results', report['test'])
    from build import build
    build(destination, destination/'EmotionSpeech.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--out', type=Path, default=ROOT/'retrained')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use at least one epoch.')
    train_model(args.out, args.epochs)
