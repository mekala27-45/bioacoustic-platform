# Soundline

A browser editor for finding and correcting the boundaries of short sounds. Keep the WAV on your machine and take the annotations with you.

## Try the editor

From the repository root, run the following command with Python 3.10 or newer. Building uses only the standard library.

```sh
python soundline/build.py
```

Open `Soundline.html` in a current Chrome browser. The editor runs from disk or a secure origin. The Soundline page in Streamlit offers the same HTML as a download.

1. Listen to any of the nine regions in **Dawn sequence**. This exercise uses synthesized audio.
2. Pick a region with J or K, then use the play control. A keeps it and S skips it. Space operates the focused button or starts playback when focus is outside controls. Escape stops playback.
3. Drag a boundary, type a time, or draw a new region across the plot. The time fields use seconds and round to the nearest sample. Editing a boundary resets its decision.
4. Use **Split** when two sounds have been grouped together. Check the proposed time and adjust it if needed. A single undo restores the original event and decision. The history covers the most recent 100 edits.
5. **Clip WAV** cuts the selected interval from every original channel. **Export kept CSV** includes approved rows only. **Save review** downloads all decisions and notes as JSON. To resume, open the exact WAV again and choose **Load review**. The browser checks its SHA-256 digest before replacing any work.

The editor accepts one mono or stereo 16-bit little-endian PCM WAV, 8 to 48 kHz, at most 60 seconds and 12 MiB. Up to 1,000 regions can coexist and overlap. Time intervals include the start sample and exclude the end. Region numbers follow time order and can change after edits. Annotations live in memory until saved. A review contains the source digest and annotations, without audio or edit history.

## What the plot measures

The overview shows the extrema of both channels with square-root amplitude scaling. The spectrogram uses a periodic Hann window, a rounded 10 ms hop and zero padding at the edges. The transform has 512 samples through 24 kHz and 1,024 above it. Each bin displays the larger channel power, from −90 to 0 dB relative to a full-scale sinusoid. Opposite-phase channels therefore remain visible.

A worker sums these powers between 500 Hz and the lesser of 7.5 kHz and Nyquist. The opening threshold is 9 dB above the recording's 20th percentile band level, bounded below at −65 dB. Closing uses a 4 dB margin. The segmenter bridges gaps of up to five frames, excludes quiet tails and requires a span of six frames. Output boundaries snap to hop edges and stop at the last available sample boundary.

This favors isolated changes. Sustained audio can raise the estimated floor, short or low-frequency sounds can disappear, and a burst of interference can trigger a region. The proposed split searches for a low-energy frame inside the middle 60% of the selection. The listener decides where to cut. No species or habitat inference is made.

## Reproduce the measurements

Use Node 20 or newer. No npm packages are required.

```sh
node --test soundline/check.mjs
node soundline/benchmark.mjs > Soundline-Benchmark.json
python -m pytest -q
```

The benchmark generates 64 four-second clips plus 37 samples each, at 16 kHz. Seeds 1800 through 1863 fix the tones, level, timing and background. Each condition uses 16 clips. The first three have four swept tones per clip. Four background clips contain a short noise burst. The interactive demo is excluded.

A prediction matches a reference when temporal intersection over union is at least 0.5. Maximum-cardinality bipartite matching counts each prediction and reference at most once. The JSON includes predictions, references and matched indexes per clip.

| Condition | Matches | False positives | Misses | F1 |
| --- | ---: | ---: | ---: | ---: |
| Quiet | 64 | 0 | 0 | 1.0000 |
| Higher noise | 56 | 0 | 8 | 0.9333 |
| Close pairs | 52 | 5 | 12 | 0.8595 |
| Background only | 0 | 4 | 0 | 0.0000 |
| **Total** | **172** | **9** | **20** | **0.9223** |

Overall precision was 95.03% and recall was 89.58%. Mean absolute onset error was 13.14 ms across the 172 matches. The background group has no target events, so its recall is undefined. These figures describe generated fixtures only. Estimating field performance would require independently annotated recordings.

The repository test suite checks the build, numerical regression and Streamlit download page. On GitHub's hosted Linux image, ChromeDriver exercises the standalone file at 1,366 and 360 CSS pixels, including playback, keyboard review, split and undo, competing loads, a right-channel-only fixture, export and mismatched review rejection.
