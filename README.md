# Telugu Speech Emotion Recognition: early baselines (2025)

This repository holds my first experiments on emotion recognition from Telugu speech,
from the start of my B.Tech final-year project. It is kept as a record of where the work
began. The later, speaker-independent multilingual work (Telugu, Hindi, German, English;
MFCC vs wav2vec 2.0; FiLM language conditioning; McNemar tests) is in
[Multi-Lingual-SER-and-LID](https://github.com/shivakrishna117/Multi-Lingual-SER-and-LID).

## What is here

| File | What it does |
|---|---|
| `mfcc_features_telugu.csv` | One row per clip: the mean of 13 MFCCs over the clip, plus the label. 456 clips, 5 classes (angry 96, neutral 103, happy 94, surprised 85, sad 78). Label spellings `nuetral`/`suprised` are as in the original folders. |
| `supervised_comparison.py` | Random Forest (200 trees) and RBF SVM on the standardised features, 80/20 stratified split. |
| `train_telugu_nn.py` | PyTorch MLP (2 hidden layers, batch norm, dropout) with a grid search over layer sizes, dropout, learning rate and optimiser. Saves `best_tuned_telugu_nn.pt`, `mfcc_scaler.joblib`, `label_encoder.joblib`. |
| `test.py` | Reloads the saved MLP and prints a report on the feature file. |
| `pca.py` | 2-D PCA of the features with an SVM decision boundary, for visualisation. |
| `viz_nn.py`, `viz_sup.py` | Plots for the MLP and the classical models. |
| `web_emotion_app.py` | Gradio demo: upload a clip, get predictions from the MLP, SVM and RF. |
| `policy_nn.py` | A small 2-D CNN over a 13 x 40 MFCC patch (used in an exploratory reinforcement-learning variant; the training script is not included). |
| `trail set up/` | First scripts: dataset listing, EDA, audio preparation and a first CNN. |

## Data

The audio is from an in-house Telugu emotional speech collection and is **not included**.
`filelist_telugu.csv` lists the files with the absolute paths from my machine. Filenames
encode the speaker (e.g. `SPKF03`) and the emotion (e.g. `AN5`).

## Run

```bash
pip install torch numpy pandas scikit-learn matplotlib joblib librosa gradio
python supervised_comparison.py
python train_telugu_nn.py
python web_emotion_app.py
```

## Known limitations (read before reusing any number)

I found these issues when I came back to this code, and they are why the later project
was rebuilt from scratch:

- **The split is not speaker-independent.** Clips are split at random, so the same speaker
  appears in train and test. Accuracy from these scripts overstates performance on new speakers.
- **The model is selected on the test set.** `train_telugu_nn.py` uses the test split for early
  stopping and for choosing the best grid-search configuration, so its best accuracy is
  optimistic.
- **`test.py` evaluates on every clip**, including the training clips; it is a sanity check, not
  a test result.
- **Features are minimal:** a 13-value clip average loses all timing and prosody (pitch, energy,
  speaking rate).

The multilingual project fixes the first three with speaker-disjoint train/validation/test
splits and reports UAR and McNemar tests on the held-out speakers.
