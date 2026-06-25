import os
import numpy as np
import pandas as pd
import librosa


def extract_features(waveform: np.ndarray, sample_rate: int) -> dict:
    """Extract a fixed-length feature vector from a single audio waveform."""
    y = np.array(waveform, dtype=np.float32)
    sr = int(sample_rate)
    features = {}

    # ── Rhythmic features ────────────────────────────────────────────────────
    # Tempo and beat strength describe how regular and prominent the rhythmic
    # pulse is. Zero-crossing rate and onset density capture transient activity
    # — how frequently the signal changes sign and how densely attack events occur.
    # Together these reveal whether a track has a rigid, quantized feel (common
    # in programmatic/AI-generated music) or a more fluid, human-performed groove.
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    features["tempo"] = float(np.atleast_1d(tempo)[0])

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    valid_beats = beats[beats < len(onset_env)]
    features["beat_strength"] = float(np.mean(onset_env[valid_beats])) if len(valid_beats) > 0 else 0.0

    features["zero_crossing_rate"] = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    duration = len(y) / sr
    onsets = librosa.onset.onset_detect(y=y, sr=sr)
    features["onset_density"] = float(len(onsets) / duration) if duration > 0 else 0.0

    # ── Energy and dynamics ──────────────────────────────────────────────────
    # RMS energy measures average loudness across the track. Dynamic range
    # measures how much loudness varies from the quietest to loudest frame.
    # AI-generated and heavily mastered music often exhibits unnaturally compressed
    # dynamics (low dynamic range), while acoustic or live recordings breathe more.
    rms = librosa.feature.rms(y=y)[0]
    features["rms_energy"] = float(np.mean(rms))
    features["dynamic_range"] = float(np.max(rms) - np.min(rms))

    # ── Timbral / spectral shape ─────────────────────────────────────────────
    # These three descriptors characterise how energy is distributed across the
    # frequency axis. Spectral centroid ≈ perceived brightness (higher = brighter);
    # spectral bandwidth ≈ spread of active frequency content; spectral rolloff ≈
    # the frequency below which 85 % of spectral energy is concentrated. Together
    # they fingerprint the broad timbral character of a genre without requiring
    # frame-level analysis.
    features["spectral_centroid"] = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    features["spectral_bandwidth"] = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    features["spectral_rolloff"] = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))

    # ── MFCCs (mean + std per coefficient) ──────────────────────────────────
    # MFCCs encode the short-term power spectrum on a perceptually-scaled
    # (mel) frequency axis and are the most compact timbral representation
    # available. Each coefficient is a time series — one scalar per analysis
    # frame — but classifiers and PCA require a fixed-length input vector.
    #
    # We take per-coefficient mean and std rather than raw frame sequences for
    # two reasons:
    #   1. Fixed length: tracks differ in duration, so raw frame matrices can't
    #      be stacked into a rectangular feature table without arbitrary padding
    #      or truncation, both of which distort the representation.
    #   2. Length invariance: mean and std are summary statistics that don't
    #      scale with the number of frames. The mean captures the average timbral
    #      character of the track; the std captures how much that character varies
    #      internally (e.g. a track that shifts texture). Together they preserve
    #      the discriminative information while producing a flat, 26-dimensional
    #      subvector regardless of how long the audio is.
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i]))

    # ── Chroma features (mean + std per pitch class) ─────────────────────────
    # Chroma maps spectral energy onto the 12 pitch classes (C, C#, D, … B),
    # capturing harmonic and tonal content independently of octave and instrument
    # timbre. Different genres gravitate toward different chord vocabularies and
    # modal flavours — classical tends toward diatonic clusters, blues toward
    # pentatonic patterns, metal toward power chords — making chroma a strong
    # genre discriminator. Mean and std are taken for the same fixed-length
    # reasons as MFCCs above.
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    for i in range(12):
        features[f"chroma_{i+1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i+1}_std"] = float(np.std(chroma[i]))

    # ── Harmonic-to-noise ratio ──────────────────────────────────────────────
    # HNR (in dB) measures the ratio of periodic/harmonic energy to aperiodic
    # (noise, breath, percussion) energy. High HNR → clean tonal content;
    # low HNR → noisy or heavily percussive signal. We use HPSS (Harmonic-
    # Percussive Source Separation) to isolate the harmonic component, then
    # compare its energy to the residual. A small epsilon prevents log(0).
    y_harmonic, y_residual = librosa.effects.hpss(y)
    eps = 1e-10
    hnr = 10 * np.log10((np.sum(y_harmonic ** 2) + eps) / (np.sum(y_residual ** 2) + eps))
    features["harmonic_to_noise_ratio"] = float(hnr)

    return features


DATA_ROOT = (
    r"C:\Users\vyomv\.cache\huggingface\hub"
    r"\datasets--storylinez--gtzan-music-genre-dataset"
    r"\snapshots\ddc37600cb4de661f1b6ba707dfcca45f56af6ee"
)


def process_dataset(output_path: str = "data/processed/features.parquet") -> None:
    """Walk DATA_ROOT, load each .wav with librosa, run extract_features, save to Parquet.

    We write Parquet rather than CSV for three reasons:
    - Type fidelity: Parquet stores typed binary columns (float64), eliminating
      the silent precision loss and costly parse overhead of CSV's text encoding.
    - Columnar I/O: downstream PCA only needs the feature columns; Parquet lets
      pandas skip irrelevant columns at read time, which matters as the feature
      count grows.
    - Compression: numeric Parquet files are typically 5–10× smaller than
      equivalent CSVs, reducing storage and I/O time for repeated experiments.
    """
    wav_files = []
    for dirpath, _, filenames in os.walk(DATA_ROOT):
        for fname in filenames:
            if fname.lower().endswith(".wav"):
                wav_files.append(os.path.join(dirpath, fname))

    total = len(wav_files)
    print(f"Found {total} .wav files under {DATA_ROOT}\n")

    records = []
    for idx, file_path in enumerate(sorted(wav_files)):
        genre = os.path.basename(os.path.dirname(file_path))

        try:
            waveform, sample_rate = librosa.load(file_path, sr=22050, duration=30)
            features = extract_features(waveform, sample_rate)
            features["genre"] = genre
            records.append(features)
        except Exception as e:
            print(f"  [{idx + 1}/{total}] Skipped {os.path.basename(file_path)} — {e}")
            continue

        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            print(f"  [{idx + 1}/{total}] processed")

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"\nSaved {len(df)} rows × {len(df.columns)} columns → {output_path}")


if __name__ == "__main__":
    process_dataset()
