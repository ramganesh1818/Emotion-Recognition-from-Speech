# Emotion recognition from speech

ToneLab compares a recording with three examples of acted tone — **happy, sad
and angry**. It uses Mel-frequency cepstral coefficients (MFCCs) and an ensemble
of three 1D convolutional neural networks (CNNs). All inference runs on your PC.

## Run the app on Windows

1. Extract the ZIP. Open **EmotionSpeech.html** in Edge or Chrome. You can move
   the HTML file by itself. It contains the neural networks and three examples.
2. Select an example and click play. Listen to how the same person changes the
   delivery of the same words. The app analyzes the audio again each time.
3. Click **Record voice**, allow microphone access and speak for 2–5 seconds.
   Click **Stop**. Recording ends automatically just before 12 seconds.
4. Or click **Open audio** and select a short speech file. PCM WAV works best.
   Other formats depend on your browser. The app accepts 0.6–12 seconds and
   files up to 12 MB. It rejects silence and clips with too little active audio.
5. Compare all three scores. Open **Model details** to see the test results.
   Your audio stays in the tab. Reloading removes your recording from the app.

For a quick experiment, say “The package arrived this morning” three times.
Keep the distance to the microphone fixed and change only your delivery.
Then compare a quiet room with a noisy room. Watch for changes in the top label.

## What happens when you press Stop

1. The app converts the audio to mono at 16,000 samples per second. It removes
   the DC offset, normalizes the peak and trims quiet edges using frame energy.
2. A 512-sample Hann window looks at 32 milliseconds at a time. The window moves
   by 10 milliseconds. An FFT describes the frequencies present in each frame.
3. Forty Mel filters summarize the frequency spectrum. Taking the logarithm
   and a cosine transform gives 20 MFCCs per frame. They describe the shape
   of the sound spectrum. The program adds log RMS energy, zero-crossing rate,
   spectral centroid, periodicity and a pitch estimate from autocorrelation.
4. Interpolation maps each clip to 128 time steps. The 25 channels are
   standardized using training statistics and clipped to ±5 standard deviations.
5. Three CNN blocks scan the sequence with 32, 48 and 48 filters of width five.
   Each block has batch normalization, ReLU, max pooling and training dropout.
   Temporal means and standard deviations feed a linear layer with three outputs.
6. Three independently initialized networks average their softmax scores.
   The highest score wins. “Weak match” means the top score is below 55%.
   This display threshold is a heuristic. Scores are not calibrated probabilities
   of someone's internal emotions.

Training uses AdamW, a cosine learning-rate schedule, label smoothing and
training-only feature offsets and time masking. Each network trains for 50
epochs. Lowest validation loss selects its checkpoint. Seeds 17, 41 and 73
selected epochs 32, 50 and 27. The exported model folds batch normalization
into convolution weights, which lets the browser run without a model library.

## Data and evaluation

The project includes 576 converted WAV files from the RAVDESS audio-only speech
set. The third field of each filename encodes emotion (03 happy, 04 sad, 05
angry). The final field gives the actor number. Each of 24 actors contributes
eight clips per class. Filenames provide training labels only. The app and
prediction script use waveform features for inference.

| Group | Actors | Clips | Use |
| --- | --- | ---: | --- |
| Training | 01–14 | 336 | Fit weights and normalization |
| Validation | 15–18 | 96 | Choose epochs |
| Test | 19–24 | 144 | Evaluate on different speakers |

The ensemble achieved 70.83% validation accuracy and **81.25% test accuracy**
(117/144) with macro F1 **0.811**. Results depend on the speaker split. The
three demonstration clips were selected from the test group to illustrate
correct matches. Consult the full test set for performance.

| Actual label | Predicted happy | Predicted sad | Predicted angry | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Happy | 34 | 6 | 8 | 82.93% | 70.83% | 0.764 |
| Sad | 4 | 42 | 2 | 80.77% | 87.50% | 0.840 |
| Angry | 3 | 4 | 41 | 80.39% | 85.42% | 0.828 |

Precision measures how often a predicted label was correct. Recall measures
how many clips of that class the model found. F1 balances both. Macro F1
gives equal weight to each class. For example, the model identified 34 out
of 48 happy clips and confused eight happy clips with anger.

### Limitations

The actors speak two scripted English sentences. Real conversations, other
languages, different accents, microphones and background noise may produce
worse results. The classifier has no neutral or unknown class. Noise or music
can pass the volume check. Use it for learning and demonstrations only.
It cannot establish someone's mental state or support decisions about people.

## Optional Python and VS Code setup

The browser app needs no Python installation. To study or retrain the model,
use 64-bit Python 3.12 and VS Code. No GPU is required. Initial package
installation needs internet access. PyTorch is a large download.

1. In VS Code select **File → Open Folder** and choose the extracted folder
   containing train.py and requirements.txt.
2. Select **Terminal → New Terminal**. Run each command below separately in
   PowerShell. Using the virtual environment's Python directly avoids activation
   and PowerShell execution policy issues.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py data\Actor_19\03-01-03-01-01-02-19.wav
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The example should print **Happy** with a score around 85.8%. To test a
different WAV, replace the last argument of the prediction command with its
path in double quotes. For example, use `"C:\Audio\my voice.wav"`.

3. To train again, run the following command in the same folder.

```powershell
.\.venv\Scripts\python.exe train.py
```

The script extracts features from the included files and writes a new model,
metrics, prediction table, training history and app under **retrained**.
Open the HTML file there to use your new model. The original results stay
intact. Rerunning replaces files in retrained. CPU libraries and hardware may
change the exact numbers. Use `--epochs 2` for a short pipeline check.

To test the newly trained model from Python, run this command.

```powershell
.\.venv\Scripts\python.exe predict.py data\Actor_19\03-01-03-01-01-02-19.wav --model retrained\model.json
```

## Files to explore

| File or folder | Purpose |
| --- | --- |
| EmotionSpeech.html | Portable offline app, including the trained model |
| data | All 576 selected 16 kHz WAVs, grouped by actor |
| speech.py | Audio loading, MFCCs and other voice features |
| network.py | PyTorch CNN and weight export |
| train.py | Speaker split, training, evaluation and app generation |
| predict.py | NumPy inference from a WAV file |
| results/model.json | Trained weights, normalization and labels |
| results/metrics.json | Scores, confusion matrix and actor groups |
| results/history.csv | Validation loss and accuracy by epoch and seed |
| results/predictions.csv | Expected label, prediction and scores for each test file |
| web | Editable HTML template, CSS, browser feature extraction and inference |
| build.py | Rebuild the portable app after editing web files |
| prepare.py | Optional conversion of the original RAVDESS speech ZIP |
| tests | Input validation, actor split and exported model checks |
| LICENSE.txt | Attribution, changes and non-commercial sharing terms |

After changing web files, run `.\.venv\Scripts\python.exe build.py` to
regenerate the main HTML app. Opening the template in web directly will fail
because its model and scripts have not been embedded.

## Troubleshooting

- **No microphone permission** — allow access in Windows privacy settings and
  the browser. You can always record a WAV with Windows Sound Recorder and
  choose Open audio. With Python installed, another option is to put only the
  portable HTML in a new folder, open a terminal there and run
  `py -m http.server 8000 --bind 127.0.0.1`. Visit
  <http://127.0.0.1:8000/EmotionSpeech.html> and press Ctrl+C when done.
- **The file opens as code** — right-click the extracted HTML, choose Open
  with and select Microsoft Edge or Google Chrome.
- **Python not found** — the optional development commands assume the Python
  launcher and Python 3.12. If `python --version` already shows 3.12, use
  `python -m venv .venv` for the first command.
- **Missing data** — extract the entire project before training. If rebuilding
  from source, download Audio_Speech_Actors_01-24.zip from the record below.
  Run `.\.venv\Scripts\python.exe prepare.py "C:\Downloads\Audio_Speech_Actors_01-24.zip"`
  with the correct path. This regenerates the converted files in data.
- **Quiet or distorted audio** — avoid clipping, turn off background music,
  and use a clear, short sentence. A failed upload leaves the previous result
  on screen with an error message.

## Credit

Steven R. Livingstone and Frank A. Russo (2018), [RAVDESS dataset](https://doi.org/10.5281/zenodo.1188976)
and [research paper](https://doi.org/10.1371/journal.pone.0196391).
See LICENSE.txt for changes and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
