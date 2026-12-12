import math

import numpy as np
import pytest

from acoustics import (
    analyze_signal_quality,
    calculate_acoustic_indices,
    calculate_biodiversity_indices,
    calculate_health_score,
    classify_habitat,
    detect_audio_format,
)

SR = 22050


def tone(freq, seconds=1.0, amp=0.5):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize(
    "head,expected",
    [
        (b"RIFF\x00\x00\x00\x00WAVE", "wav"),
        (b"fLaC\x00\x00", "flac"),
        (b"OggS\x00\x02", "ogg"),
        (b"ID3\x04\x00", "mp3"),
        (b"\xff\xfb\x90\x00", "mp3"),
        (b"\x00\x00\x00\x20ftypM4A ", "m4a"),
        (b"abc", "unknown"),
        (b"\x00\x01\x02\x03\x04\x05\x06\x07", "unknown"),
    ],
)
def test_detect_audio_format(head, expected):
    assert detect_audio_format(head) == expected


def test_ndsi_is_positive_for_a_bird_band_tone():
    indices = calculate_acoustic_indices(tone(4000), SR)
    assert indices["NDSI"] > 0.9


def test_ndsi_is_negative_for_a_low_band_tone():
    indices = calculate_acoustic_indices(tone(1500), SR)
    assert indices["NDSI"] < -0.9


def test_noise_is_more_even_than_a_pure_tone():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.3, SR).astype(np.float32)
    assert (
        calculate_acoustic_indices(noise, SR)["AEI"]
        > calculate_acoustic_indices(tone(4000), SR)["AEI"]
    )


def test_indices_are_finite():
    indices = calculate_acoustic_indices(tone(3000), SR)
    assert set(indices) == {"ACI", "ADI", "AEI", "NDSI"}
    assert all(math.isfinite(v) for v in indices.values())


def test_health_score_base_and_bonuses():
    score, parts = calculate_health_score({"NDSI": 0.0, "ACI": 0, "ADI": 0, "AEI": 0})
    assert score == 50
    assert parts == {"base": 50.0, "aci_bonus": 0, "adi_bonus": 0, "aei_bonus": 0}

    score, parts = calculate_health_score({"NDSI": 0.0, "ACI": 900, "ADI": 9, "AEI": 0.999})
    assert score == 65


@pytest.mark.parametrize("ndsi", [-5.0, 5.0])
def test_health_score_is_clamped(ndsi):
    score, _ = calculate_health_score({"NDSI": ndsi, "ACI": 900, "ADI": 9, "AEI": 0.999})
    assert 0 <= score <= 100


def test_habitat_for_a_rich_soundscape_is_forest():
    best, conf = classify_habitat({"ACI": 950, "ADI": 9.5, "AEI": 0.99, "NDSI": 0.7})
    assert best == "Dense Forest"
    assert sum(conf.values()) == pytest.approx(1.0)


def test_habitat_for_a_low_ndsi_soundscape_is_urban():
    best, _ = classify_habitat({"ACI": 300, "ADI": 5, "AEI": 0.9, "NDSI": -0.2})
    assert best == "Urban Park"


def test_biodiversity_of_an_even_community():
    species = [{"confidence": 0.9} for _ in range(4)]
    out = calculate_biodiversity_indices(species)
    assert out["richness"] == 4
    assert out["shannon"] == pytest.approx(math.log(4), abs=1e-6)
    assert out["simpson"] == pytest.approx(0.75)
    assert out["evenness"] == pytest.approx(1.0, abs=1e-6)


def test_biodiversity_of_no_species():
    assert calculate_biodiversity_indices([]) == {
        "shannon": 0,
        "simpson": 0,
        "richness": 0,
        "evenness": 0,
    }


def test_signal_quality_flags_clipping():
    clean = analyze_signal_quality(tone(1000, amp=0.5), SR)
    clipped = analyze_signal_quality(np.clip(tone(1000, amp=2.0), -1, 1), SR)
    assert clean["clipped_samples"] == 0
    assert clipped["clip_percentage"] > 10


def test_signal_quality_measures_snr_of_bursts():
    quiet = np.zeros(SR, dtype=np.float32) + 1e-4
    loud = tone(1000, seconds=1.0, amp=0.5)
    out = analyze_signal_quality(np.concatenate([quiet, loud]), SR)
    assert out["snr_db"] > 30
    assert out["quality_rating"] == "Excellent"
