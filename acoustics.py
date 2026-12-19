"""Acoustic analysis functions used by the Streamlit app.

Everything here is plain NumPy with no Streamlit import, so it can be tested
on its own. app.py imports these functions and adds the user interface.
"""

import numpy as np


def detect_audio_format(data_bytes):
    """Infer audio format from magic bytes"""
    if len(data_bytes) < 4:
        return "unknown"
    if data_bytes[:4] == b'RIFF':
        return "wav"
    if data_bytes[:4] == b'fLaC':
        return "flac"
    if data_bytes[:4] == b'OggS':
        return "ogg"
    if data_bytes[:3] == b'ID3':
        return "mp3"
    # MP3 frame sync
    if len(data_bytes) > 1 and data_bytes[0] == 0xFF and (data_bytes[1] & 0xE0) == 0xE0:
        return "mp3"
    if data_bytes[4:8] == b'ftyp':
        return "m4a"
    return "unknown"


def calculate_acoustic_indices(audio_data, sr=22050):
    """Calculate ACI, ADI, AEI, NDSI with detailed methodology"""
    # ACI - Acoustic Complexity Index
    frame_length = int(sr * 0.1)
    frames = [audio_data[i:i+frame_length] for i in range(0, len(audio_data) - frame_length, frame_length)]

    temporal_var = []
    for frame in frames:
        if len(frame) > 0:
            temporal_var.append(np.std(frame))

    aci = np.sum(temporal_var) / len(temporal_var) * 100 if len(temporal_var) > 0 else 850.0

    # ADI - Acoustic Diversity Index (Shannon entropy)
    spectrum = np.abs(np.fft.fft(audio_data))
    spectrum_normalized = spectrum / (np.sum(spectrum) + 1e-10)
    adi = -np.sum(spectrum_normalized * np.log(spectrum_normalized + 1e-10))

    # AEI - Acoustic Evenness Index
    freq_bins = 10
    bin_size = len(spectrum) // freq_bins
    bin_energies = [np.sum(spectrum[i*bin_size:(i+1)*bin_size]) for i in range(freq_bins)]
    bin_energies = np.array(bin_energies) / (np.sum(bin_energies) + 1e-10)
    aei = -np.sum(bin_energies * np.log(bin_energies + 1e-10)) / np.log(freq_bins)

    # NDSI - Normalized Difference Soundscape Index
    freqs = np.fft.fftfreq(len(audio_data), 1/sr)
    bio_mask = (np.abs(freqs) >= 2000) & (np.abs(freqs) <= 8000)
    anthro_mask = (np.abs(freqs) >= 1000) & (np.abs(freqs) <= 2000)

    bio_energy = np.sum(spectrum[bio_mask])
    anthro_energy = np.sum(spectrum[anthro_mask])

    ndsi = (bio_energy - anthro_energy) / (bio_energy + anthro_energy + 1e-10)

    return {
        'ACI': float(aci),
        'ADI': float(adi),
        'AEI': float(aei),
        'NDSI': float(ndsi)
    }


def calculate_health_score(indices):
    """Calculate ecosystem health score with detailed breakdown"""
    base_score = (indices['NDSI'] + 1) * 50
    aci_bonus = 5 if indices['ACI'] > 850 else 0
    adi_bonus = 5 if indices['ADI'] > 8.5 else 0
    aei_bonus = 5 if indices['AEI'] > 0.995 else 0

    total = base_score + aci_bonus + adi_bonus + aei_bonus
    return max(0, min(100, total)), {
        'base': base_score,
        'aci_bonus': aci_bonus,
        'adi_bonus': adi_bonus,
        'aei_bonus': aei_bonus
    }


def analyze_signal_quality(audio_data, sr):
    """Comprehensive signal quality metrics"""
    rms = np.sqrt(np.mean(audio_data**2))
    peak = np.max(np.abs(audio_data))

    # SNR estimation (using quietest 10% as noise floor)
    frame_len = int(sr * 0.05)
    frame_energies = []
    for i in range(0, len(audio_data) - frame_len, frame_len):
        frame_energies.append(np.sqrt(np.mean(audio_data[i:i+frame_len]**2)))
    frame_energies = np.array(frame_energies)

    noise_floor = np.percentile(frame_energies, 10)
    signal_level = np.percentile(frame_energies, 90)
    snr = 20 * np.log10((signal_level + 1e-10) / (noise_floor + 1e-10))

    # Dynamic range
    dynamic_range = 20 * np.log10((peak + 1e-10) / (noise_floor + 1e-10))

    # Clipping detection
    clip_threshold = 0.99
    clipped_samples = np.sum(np.abs(audio_data) > clip_threshold)
    clip_percentage = (clipped_samples / len(audio_data)) * 100

    # DC offset
    dc_offset = np.mean(audio_data)

    return {
        'snr_db': float(snr),
        'dynamic_range_db': float(dynamic_range),
        'rms_level': float(rms),
        'peak_level': float(peak),
        'crest_factor': float(peak / (rms + 1e-10)),
        'clipped_samples': int(clipped_samples),
        'clip_percentage': float(clip_percentage),
        'dc_offset': float(dc_offset),
        'noise_floor': float(noise_floor),
        'quality_rating': 'Excellent' if snr > 20 and clip_percentage < 0.1 else
                          'Good' if snr > 12 and clip_percentage < 1 else
                          'Fair' if snr > 6 else 'Poor'
    }


def classify_habitat(indices):
    """Classify habitat type based on acoustic index patterns"""
    aci, adi, aei, ndsi = indices['ACI'], indices['ADI'], indices['AEI'], indices['NDSI']

    scores = {
        'Dense Forest': 0,
        'Wetland': 0,
        'Urban Park': 0,
        'Grassland': 0,
        'Coastal': 0
    }

    # NDSI-based scoring
    if ndsi > 0.5:
        scores['Dense Forest'] += 3
        scores['Wetland'] += 2
    elif ndsi > 0.1:
        scores['Grassland'] += 2
        scores['Coastal'] += 2
    else:
        scores['Urban Park'] += 3

    # ACI-based scoring
    if aci > 900:
        scores['Dense Forest'] += 2
        scores['Wetland'] += 2
    elif aci > 500:
        scores['Grassland'] += 1
        scores['Coastal'] += 1
    else:
        scores['Urban Park'] += 2

    # ADI-based scoring
    if adi > 9:
        scores['Dense Forest'] += 2
        scores['Wetland'] += 1
    elif adi > 7:
        scores['Wetland'] += 2
        scores['Coastal'] += 1

    # AEI-based scoring
    if aei > 0.997:
        scores['Grassland'] += 1
        scores['Coastal'] += 1

    total = sum(scores.values()) + 1e-10
    confidences = {k: v/total for k, v in scores.items()}
    best = max(scores, key=scores.get)

    return best, confidences


def calculate_biodiversity_indices(detected_species):
    """Calculate Shannon-Wiener and Simpson's diversity indices"""
    if not detected_species:
        return {'shannon': 0, 'simpson': 0, 'richness': 0, 'evenness': 0}

    n = len(detected_species)
    confidences = np.array([s['confidence'] for s in detected_species])
    proportions = confidences / (np.sum(confidences) + 1e-10)

    # Shannon-Wiener H'
    shannon = -np.sum(proportions * np.log(proportions + 1e-10))

    # Simpson's 1-D
    simpson = 1 - np.sum(proportions ** 2)

    # Species Richness
    richness = n

    # Evenness (Pielou's J)
    max_diversity = np.log(n) if n > 1 else 1
    evenness = shannon / (max_diversity + 1e-10)

    return {
        'shannon': float(shannon),
        'simpson': float(simpson),
        'richness': richness,
        'evenness': float(min(evenness, 1.0))
    }
