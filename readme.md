# 🎧 KeyLeak — Acoustic Side-Channel Attacks on Laptop Keyboards

![Python](https://img.shields.io/badge/python-3.12-blue)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

**Can a microphone tell which key you pressed, and can you stop it?**

Every key on a keyboard sounds slightly different. KeyLeak is a machine-learning attack and defence study: it identifies keystrokes (A-Z) from audio alone, then tests simple defences and an attacker who adapts to them.

> **All data is my own.** Every recording was made by me, on my own laptop, with its built-in microphone. No downloaded dataset, no outside audio and no pre-trained model is used. Every model is trained from scratch.

*Course project: UML501 Machine Learning, Thapar Institute of Engineering and Technology. Guide: Amrita Kaur.*

---

## What it does

**Attack**
- Records keystroke audio from a laptop's built-in keyboard and microphone, with a key logger that gives the exact time of every press
- Cuts a 60 ms clip around each key press and turns it into features (38 MFCC numbers for SVM / Random Forest, a 40-band log-mel spectrogram for the neural network)
- Classifies the pressed key with an SVM, a Random Forest and a small neural network

**Defence**
- Tests physical dampening (cloth) and controlled background noise (white noise)
- Measures how much each reduces classification accuracy
- Runs an adaptive-attacker experiment: can an attacker retrain on defended audio and recover?

**Live demo**
- `demo/live_guess.py` records 5 seconds from the microphone, finds the clicks from the audio alone, and prints the model's top-3 guesses

## Pipeline

```text
Recording + key log -> 60 ms clip around each press -> features
      -> SVM / Random Forest / neural network -> Session-separated evaluation
      -> Defence and adaptive-attacker experiments -> Live demo
```

## Evaluation approach

- The attacker is always tested on a recording session it has **never heard**. A random split lets the model recognise the session instead of the key: the same SVM scores 52% with a random split but 36% on unheard sessions.
- Development: leave-one-session-out on five clean sessions (06, 07, 11, 14, 15).
- Final test: clean session 16, kept out of every choice and scored once.
- Metrics: top-1, top-3 and top-5 accuracy, plus a confusion matrix. Chance is 3.8%, 11.5% and 19.2%. Each test session has 130 presses, so about +/-8.6 points at 95%.
- Every session is labelled with its condition (`clean`, `dampened`, `noisy`). Rejected or unreliable takes are kept and labelled, not silently dropped.

## Results

Held-out clean session (26 keys, 130 presses), trained on the five development sessions:

| Model | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| SVM (RBF, C = 10) | 53.1% | 73.1% | 83.1% |
| Random Forest (300 trees) | 49.2% | 72.3% | 79.2% |
| Neural network (PCA 100, 128 hidden units, 5 seeds) | 60.2% | 81.5% | 90.6% |

Defences (SVM trained on clean typing only, first guess correct, 47% with no defence):

| Setup | Top-1 |
|---|---|
| Cloth under the laptop stand | 34% |
| Cloth over the keys (4 sessions, average) | 27% |
| White background noise | 4-5% |

An attacker who retrains on defended typing recovers some accuracy, but stays well below the clean baseline (white noise: up to about 16.5% with three noisy training sessions plus clean ones; cloth: about 28-31%).

Password simulation (idealised upper bound): a median of about 824 guesses for an 8-letter password and about 98 for a 6-letter one, against about 10^11 and 1.5 x 10^8 for blind guessing.

Live-demo replay on session 16 (three presses combined, found from the audio alone): 65% top-1 and 88% top-3 on 26 letters (a small test, about +/-18 points). Two live microphone runs of five rounds each gave 3 of 10 correct first and 8 of 10 in the top three.

The full analysis, with figures, is in `final_notebook/KeyLeak_Full_Analysis.ipynb` (an HTML copy is next to it).

## Data

- 20 sessions recorded, 15 used (about 1,950 labelled key presses). Sessions 01-05 were early pilots and are kept as raw data but not used.
- Each session: 26 letters x 5 presses, recorded as 5-second bursts at 44.1 kHz mono, with a key logger.
- Problems found and fixed during cleaning: near-silent pilot clips, Windows noise suppression changing the audio, hand-typed press counts that were wrong, audio and key log out of step by about 0.6 s (recorder rewritten), clipping.
- The raw recordings are not included in the repository because of their size.

## Tech stack

Python 3.12 · NumPy · SciPy · Librosa · scikit-learn · Pandas · SoundDevice · SoundFile · pynput · Matplotlib · joblib · Jupyter

## Quick start

```bash
git clone <your-repo-url>
cd AcousticKeyword

python -m venv acoustic
acoustic\Scripts\activate        # Windows

pip install numpy pandas scipy matplotlib seaborn librosa sounddevice soundfile scikit-learn pynput joblib jupyter
```

Live demo (needs a microphone):

```bash
python demo/live_guess.py --rounds 5
```

Recording and analysis scripts:

```bash
python src/test_microphone.py     # check your microphone
python src/recording.py           # record a keystroke session (with key-press log)
python src/extract_features.py    # clips + MFCC features -> results/
python src/train_eval.py          # train on some sessions, test on another
python src/eval_defences.py       # clean-trained attacker vs defended sessions
python src/eval_adaptive.py       # adaptive attacker
python demo/train_demo_model.py   # retrain the demo model
```

## Project structure

```text
├── src/             # recording, feature extraction and evaluation scripts
├── demo/            # live demo, demo model and demo logs
├── final_notebook/  # full analysis notebook (all experiments and figures)
├── dataset/         # recording metadata (raw audio not tracked)
├── notebooks/       # exploration
├── models/          # trained models
├── results/         # feature files and metrics
└── report/          # write-up
```

## Limitations

One laptop, one typist and one room. About 130 test presses per session, so each number carries a margin of several points. The model's printed confidence is not the chance of being right (it is overconfident). Segmentation in the main experiments uses logged key-press times, which a real attacker would not have, although the live demo finds clicks from the audio alone. The neural network is a small scikit-learn MLP because the dataset is small and the laptop has no GPU. Results show the shape of the effect, not exact figures for other keyboards or people.

## Future work

Words instead of single letters (HMM plus a language model), other keyboards and typists, deeper models with more data, probability calibration, and stronger attackers against the noise defence.

## Related work

Asonov and Agrawal (2004), Zhuang, Zhou and Tygar (CCS 2005), Harrison, Toreini and Mehrnezhad (2023, arXiv:2308.01074), Ayati, Park, Cai and Botacin (WOOT 2025, arXiv:2504.11622).

## Ethics

Built for academic study of a known vulnerability class. All audio is recorded from the author's own keyboard. No third-party typing, passwords or private data is captured or used.

## Author

**Yashti Mittal** — B.Tech Computer Engineering, Thapar Institute of Engineering and Technology
