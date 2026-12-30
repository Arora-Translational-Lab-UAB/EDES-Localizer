# How the method works

All of it is in one file, [`method.py`](../src/edes_localizer/method.py). Its functions are the study code.

| Step | What happens | Function |
|---|---|---|
| 1 | Read every frame as grayscale at its native size. No cropping, resizing or normalization. | `load_video_frames` |
| 2 | Reshape the video to a matrix: one row per frame, one column per pixel. | `localize` |
| 3 | Singular value decomposition (SVD). Keep the first three left singular vectors. Each is a signal over time. | `localize` |
| 4 | Convert each of the three signals to z-scores. | `localize` |
| 5 | Keep one signal (rule below). | `choose_pc` |
| 6 | Pad both ends of the signal, then find peaks and troughs with a prominence of at least 0.6. | `detect_peaks_and_troughs` |

## Step 5: which of the three signals is kept

1. Find the strongest frequency of the signal with an FFT, and cut the signal into cycles of that length.
2. Count the zero crossings in each cycle. A regular heartbeat gives nearly the same count every cycle.
3. Keep the signal whose counts vary least (lowest variance).
4. On a tie, keep the tied signal with the largest share of its energy at one frequency (FFT dominance).
5. If no signal has two full cycles, keep the one with the largest FFT dominance.

The results say which rule decided: `minimum_ZC_variance`, `ZC_tie_broken_by_FFT` or `FFT_fallback_no_valid_ZC`.

## Step 6: why the ends are padded

The peak finder (SciPy's `find_peaks`) can never return the first or last sample of a signal. One extra
sample is therefore added at the front and one at the back: −∞ when looking for peaks, +∞ when looking for
troughs. This lets the first and last frames be detected.

The side effect is that the first or last frame is often listed even when it is not a true ED or ES frame,
because the video simply starts or stops there. The paper lists this as a limitation.

`--no-padding` turns this off. In the paper that is a sensitivity analysis, not the main method.

## What the method does not do

- **It does not say which group is ED.** The sign of a singular vector is arbitrary, so in one video the
  peaks are ED and in another they are ES.
- **It does not detect clinical events** such as mitral valve closure or the QRS onset. It finds turning
  points in the overall image motion.
- **It can follow other motion**, for example breathing, probe movement or bubble destruction.

## How errors are measured

The paper scores each expert frame against the nearest detected frame. If ED and ES would both match the
same detected frame, the code uses the next nearest one, so that the two differ.

This uses the expert label to choose which detected frame to score. It measures how close the *nearest*
detected frame is. It does not measure how well the method would do if it had to pick one ED and one ES
frame by itself. It also rewards detecting many frames, so report the number of detected frames
(`Candidate_Count`) next to the error, as the paper does.

Errors in ms use each video's own frame rate: frames × 1000 / FPS. Negative means earlier than the expert.
