# EMG signal processing practice

Small, beginner-friendly Python notebooks for learning how to analyse
electromyography (EMG): from a raw signal to filtering, envelopes, features
and a first gesture classifier. Everything uses **public datasets** only.

> **Resumen en español:** repositorio para practicar análisis de señales de EMG
> en Python con datos públicos. El notebook 01 compara EMG de aguja normal,
> miopático y neuropático; el notebook 02 usa EMG de superficie del antebrazo
> (8 canales) para reconocer gestos de la mano, la base del control
> mioeléctrico de prótesis y brazos robóticos. El código está comentado paso
> a paso.

## What's inside

| Path | What it does |
|---|---|
| `notebooks/01_needle_emg_basics.ipynb` | Healthy vs. myopathic vs. neuropathic needle EMG: plotting, power spectrum, band-pass filter, rectification, envelope, features (RMS, zero crossings, median frequency). |
| `notebooks/02_surface_emg_gestures.ipynb` | 8-channel forearm surface EMG: filtering, envelopes, a muscle activation map per gesture, windowed features and an LDA gesture classifier. |
| `src/emgtools.py` | The helper functions used by both notebooks (loading, filters, envelope, features, windowing), each explained in comments. |
| `scripts/download_data.py` | Downloads both datasets into `data/` (not committed to git). |
| `figures/` | Plots saved by the notebooks. |

## Run it in your browser (easiest: Google Colab, nothing to install)

Click a button, sign in with Google, then choose **Runtime > Run all**
(in Spanish: **Entorno de ejecución > Ejecutar todo**). The first cell copies
the repository and downloads the data for you.

| Notebook | Open |
|---|---|
| 01 · Needle EMG basics | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aledyk/emg-signal-processing-practice/blob/main/notebooks/01_needle_emg_basics.ipynb) |
| 02 · Surface EMG gestures | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aledyk/emg-signal-processing-practice/blob/main/notebooks/02_surface_emg_gestures.ipynb) |

The buttons work when the repository is public. If Colab warns that the
notebook was not written by Google, choose **Run anyway**.

## Run it on your own computer


```bash
# 1. Get the code
git clone <this-repo-url>
cd emg-signal-processing-practice

# 2. Create a virtual environment and install the libraries
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Download the data (about 17 MB)
python scripts/download_data.py

# 4. Open the notebooks
jupyter lab notebooks/
```

Run the notebooks from top to bottom (in JupyterLab: *Run > Run All Cells*).

## The pipeline

```
raw EMG -> remove offset -> band-pass (+ notch) -> rectify -> envelope
                                     |
                                     +-> windows -> features -> classifier
```

## Data and licenses

The data is not stored in this repository. `scripts/download_data.py` gets it
from the original sources:

1. **Examples of Electromyograms** (PhysioNet, emgdb 1.0.0). Three needle EMG
   recordings from the tibialis anterior: healthy, myopathy and neuropathy.
   License: Open Data Commons Attribution License v1.0.
   <https://physionet.org/content/emgdb/1.0.0/>
2. **EMG data for gestures** (UCI Machine Learning Repository). 36 subjects,
   8-channel MYO armband, 6-7 hand and wrist gestures.
   Krilova, N., Kastalskiy, I., Kazantsev, V., Makarov, V., & Lobov, S. (2018).
   DOI: [10.24432/C5ZP5C](https://doi.org/10.24432/C5ZP5C). License: CC BY 4.0.

Please cite the original datasets (and PhysioNet, as its page asks) if you
reuse this work.

## Ideas for next steps

- Add fatigue analysis (median frequency over a long contraction).
- Compare classifiers and window lengths in notebook 02.
- Add an EOG (eye movement) notebook with a public dataset.
- Try real-time processing on a stream of samples.

## License

Code: MIT (see `LICENSE`). Data: see the licenses above.
