# Bioacoustic Ecosystem Health Assessment Platform

[![CI](https://github.com/mekala27-45/bioacoustic-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/bioacoustic-platform/actions/workflows/ci.yml)

A Streamlit app that turns environmental sound recordings into standard acoustic indices (ACI, ADI, AEI, NDSI), a 0 to 100 ecosystem health score, signal quality checks and a rule-based habitat guess.

## Review individual sounds

[Soundline](soundline/README.md) is a separate offline editor for marking time intervals by ear. Choose Soundline in the Streamlit navigation to download the editor, or run `python soundline/build.py` and open `Soundline.html`. The built-in exercise contains nine synthetic sounds. Try splitting one, undo the cut and export a reviewed clip.

## What the Streamlit analyzer does

The sidebar has four modes.

- **Single File Analysis:** upload one recording (WAV, MP3, FLAC, OGG, M4A, MPEG, AAC or MP4). The app shows the waveform and spectrograms, the four indices, the health score, loud events, signal quality (SNR, dynamic range, clipping) and a habitat guess. Results export as JSON, CSV or a PDF report.
- **Compare Recordings:** the same analysis for two recordings side by side.
- **Batch Processing:** analyze several files at once and download one CSV.
- **Historical Dashboard:** explore a built-in sample dataset or your own CSV of past results, with trends, a location map, correlations, species counts and a simple forecast.

## Limits

- **Species detection is simulated.** The species list and its confidence values are picked at random. No trained model runs in this app, so the list says nothing about what is in a recording.
- The built-in Historical Dashboard data is generated, not measured.
- The health score is a simple formula: `(NDSI + 1) * 50` plus a 5 point bonus for each of ACI, ADI and AEI above a fixed threshold, capped at 0 to 100. See `calculate_health_score` in [acoustics.py](acoustics.py).

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/mekala27-45/bioacoustic-platform.git
cd bioacoustic-platform
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. MP3 and other compressed formats need ffmpeg on the system (`packages.txt` installs it on Streamlit Community Cloud). WAV works without it.

## Tests

```bash
pip install pytest
python -m pytest -q
```

[tests/test_acoustics.py](tests/test_acoustics.py) checks the analysis math on synthetic tones and known inputs. For example, a 4 kHz tone gives NDSI above 0.9 and a 1.5 kHz tone gives NDSI below -0.9, and four equally likely species give Shannon H equal to ln 4. [tests/test_app_smoke.py](tests/test_app_smoke.py) runs the whole app headless with Streamlit AppTest in each of the four modes. CI runs both on every push and pull request.

## Project layout

```
app.py              Streamlit user interface
acoustics.py        Index, health score, habitat, biodiversity and signal quality math
tests/              pytest suite
requirements.txt    Python dependencies
packages.txt        System packages for Streamlit Community Cloud (ffmpeg, libsndfile)
.devcontainer/      Dev container for Codespaces
```

## Historical Dashboard CSV format

```csv
file_path,recording_date,location,ACI,ADI,AEI,NDSI,health_score,species_count,rare_species_detected
audio_0001.wav,2024-06-01,Forest A,850.5,8.2,0.998,0.35,72.5,25,1
```

Optional columns `latitude`, `longitude` and `hour` turn on the location map and the hour of day chart.

## Team

**Development Team:**
- Ajay Mekala - Data Science Lead
- Rithwikha Bairagoni - Ecosystem Analytics
- Srivalli Kadali - Data Engineering

**Institution:** Montclair State University

**Course:** Research Methods in Computing

## Academic use

This project is part of academic research on bioacoustic ecosystem monitoring. 

**Citation:**
```
Mekala, A., Bairagoni, R., Kadali, S. (2025). 
Bioacoustic Ecosystem Health Assessment Platform. 
Montclair State University.
```

## License

MIT License.
