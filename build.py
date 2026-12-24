"""Embed the model, test summary and three speech samples in a portable HTML file."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(results, output):
    web = ROOT/'web'
    samples = []
    for code in ('03', '04', '05'):
        wav = ROOT/'data'/'Actor_19'/f'03-01-{code}-01-01-02-19.wav'
        samples.append(base64.b64encode(wav.read_bytes()).decode('ascii'))
    html = (web/'index.html').read_text(encoding='utf-8')
    parts = {
        'CSS': (web/'style.css').read_text(encoding='utf-8'),
        'DSP': (web/'dsp.js').read_text(encoding='utf-8'),
        'UI': (web/'ui.js').read_text(encoding='utf-8'),
        'MODEL': (results/'model.json').read_text(),
        'TEST': json.dumps(json.loads((results/'metrics.json').read_text())['test']),
        'SAMPLES': json.dumps(samples),
    }
    for name, value in parts.items():
        html = html.replace('@@'+name+'@@', value)
    output.write_text(html, encoding='utf-8')
    print('Created', output)


if __name__ == '__main__':
    build(ROOT/'results', ROOT/'EmotionSpeech.html')
