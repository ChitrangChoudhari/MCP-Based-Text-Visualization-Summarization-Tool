# Music Player with Genre Classifier

A desktop MP3 player written in Python (Tkinter) that predicts the genre of the track you're listening to, covering both Western and Indian music styles.

## Features

- Play, pause, previous and next, with a seek bar and volume control
- Playlist: add several files at once, remove tracks, double-click to play
- Automatic genre prediction with a confidence score, run in the background
- **Classify Genre** button to run the prediction on demand
- Predictions are cached while the app is open

## Genres

The included model (`genre_model.pkl`) predicts 15 genres:

| Source dataset | Genres |
|---|---|
| GTZAN | blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock |
| Indian Music Genre | bollypop, carnatic, ghazal, semiclassical, sufi |

## Getting started

### Requirements

- Python 3.11 or newer (the saved model was built with scikit-learn 1.8.0)
- Tkinter (bundled with most Python installers; on Debian/Ubuntu: `sudo apt install python3-tk`)

### Installation

The repository includes audio datasets, so the download is large (over 1 GB).

```bash
git clone https://github.com/ChitrangChoudhari/Music-Player-Genre-Classifier.git
cd Music-Player-Genre-Classifier

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install pygame mutagen librosa numpy joblib scikit-learn==1.8.0
```

### Run

```bash
python Player.py
```

Run it from the project folder, because the model is loaded from the current directory.

1. Click **Add Songs** and pick one or more MP3 files.
2. Double-click a track, or press **Play**.
3. The predicted genre appears below the track name.

## How it works

`genre_features.py` reads up to the first 30 seconds of a track with librosa and builds a vector of 73 values:

| Feature | Values |
|---|---|
| MFCCs (20), mean and standard deviation | 40 |
| Chroma (12), mean and standard deviation | 24 |
| Spectral centroid, bandwidth, rolloff and zero-crossing rate, mean and standard deviation | 8 |
| Tempo | 1 |

The features are standardised and passed to a Random Forest with 300 trees. The same extraction code is used for training and playback.

## Retraining the model

```bash
python train_genre_classifier.py
```

The script reads audio from:

- `Data/gtzan/genres_original/<genre>/` ([GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification))
- `Data/img/<genre>/` ([Indian Music Genre](https://www.kaggle.com/winchester19/indian-music-genre-dataset))

It holds out 20% of the tracks for testing, prints the accuracy and a per-genre report, and **overwrites `genre_model.pkl`**.

To add or merge genres, edit the `DATASETS` list in the script.

## Project structure

```
├── Player.py                  # The music player app
├── genre_features.py          # Audio feature extraction
├── train_genre_classifier.py  # Model training
├── genre_model.pkl            # Trained model and scaler
└── Data/                      # Datasets
```

## Limitations

- Only MP3 is fully supported.
- Predictions are limited to the 15 genres above, so any other style is assigned to one of them.
- The confidence score is the share of the forest's vote, not a guarantee of correctness.
- Only the first 30 seconds are analysed, so a long intro can mislead the model.

## Security note

`genre_model.pkl` is a pickle file, which can run code when loaded. Only load model files from sources you trust.

## Acknowledgements

- [GTZAN Genre Collection](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
- [Indian Music Genre Dataset](https://www.kaggle.com/winchester19/indian-music-genre-dataset)
- [librosa](https://librosa.org/), [scikit-learn](https://scikit-learn.org/) and [pygame](https://www.pygame.org/)
