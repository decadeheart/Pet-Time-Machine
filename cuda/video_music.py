"""Original paw-dance score in D major, 144 bpm, with a timed ending."""

from functools import lru_cache

import numpy as np


SAMPLE_RATE = 48_000
BEAT = 60 / 144
TAU = 2 * np.pi


def _time(seconds):
    return np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE


def _frequency(note):
    return 440 * 2 ** ((note - 69) / 12)


def _mallet(note):
    t = _time(.64)
    phase = TAU * _frequency(note) * t
    # The upper modes of the wooden bar die away before the resonator.
    body = np.sin(phase) * np.exp(-7.4 * t)
    strike = np.sin(3.96 * phase) * np.exp(-30 * t)
    pluck = np.sin(2.005 * phase) * np.exp(-15 * t)
    return (body + .14 * strike + .22 * pluck) * (-np.expm1(-210 * t))


def _bass(note):
    t = _time(.45)
    phase = TAU * _frequency(note) * t
    tone = np.sin(phase) + .39 * np.sin(2 * phase) + .13 * np.sin(3 * phase)
    return tone * (-np.expm1(-105 * t)) * np.exp(-9 * t)


# Each entry contains three four-beat bars of mallet and bass notes.
# They share a pulse but trade rising and falling answers, with B minor
# and E minor detours before coming back to the five-second final phrase.
_BARS = (
    ((74, 78, 81, 78, 76, 74, 71, 74, 79, 78, 74, 71, 69, 73, 76, 78, 81, 78, 74),
     (50, 57, 54, 57, 43, 50, 47, 50, 45, 52, 57, 50)),
    ((78, 81, 86, 81, 78, 76, 74, 71, 74, 79, 78, 74, 73, 76, 81, 83, 81, 76, 73),
     (50, 57, 54, 57, 43, 50, 47, 50, 45, 52, 49, 52)),
    ((71, 74, 78, 81, 78, 74, 76, 79, 83, 79, 76, 71, 76, 73, 69, 73, 76, 81, 78),
     (47, 54, 50, 54, 40, 47, 43, 47, 45, 52, 49, 52)),
    ((79, 78, 74, 71, 74, 79, 81, 78, 74, 78, 81, 86, 83, 81, 76, 73, 76, 73, 69),
     (43, 50, 47, 50, 50, 57, 54, 57, 45, 52, 49, 52)),
)


@lru_cache(maxsize=8)
def _phrase(seconds, variation):
    """Cache only the three backing phrases and five possible endings."""
    track = np.zeros(seconds * SAMPLE_RATE)
    melody, bass = _BARS[variation]
    # For a short ending, resolve to the tonic on a beat with enough time
    # for the release, even when the requested length ends between beats.
    cutoff = (len(track) - round(.25 * SAMPLE_RATE)) // round(BEAT * SAMPLE_RATE)

    def place(beat, sound, gain):
        start = round(beat * BEAT * SAMPLE_RATE)
        if start >= len(track):
            return
        voice = sound[:len(track) - start] * gain
        # Taper each note even if its tail crosses the loop boundary.
        release = min(len(voice), round(.018 * SAMPLE_RATE))
        voice[-release:] *= np.linspace(1, 0, release)
        track[start:start + len(voice)] += voice

    # A pair of answering phrases in D major. Push the eighth-note pickups
    # slightly late so the little steps have a lilt.
    rhythm = (
        (0, .34), (.56, .24), (1.5, .32), (2.05, .28), (2.76, .22), (3.5, .29),
        (4, .34), (4.56, .24), (5.5, .32), (6.05, .27), (6.76, .23), (7.5, .28),
        (8, .33), (8.56, .25), (9, .31), (9.56, .24), (10, .32), (10.76, .24), (11.25, .36),
    )
    for (beat, gain), note in zip(rhythm, melody, strict=True):
        if seconds == 5 or beat < cutoff:
            place(beat, _mallet(note), gain)
    bass_beats = (0, 1.55, 2, 3.5, 4, 5.55, 6, 7.5, 8, 9.5, 10, 11.25)
    for beat, note in zip(bass_beats, bass, strict=True):
        if seconds == 5 or beat < cutoff:
            place(beat, _bass(note), .28)
    if seconds < 5:
        place(cutoff, _mallet(74), .36)
        place(cutoff, _bass(50), .28)

    # Pitched skin drum, then a brushed rim on the backbeat. A seeded
    # noise source keeps the brush texture repeatable between renders.
    t = _time(.23)
    kick = np.sin(TAU * (64 * t + 1.85 * (-np.expm1(-40 * t))))
    kick *= (-np.expm1(-600 * t)) * np.exp(-20 * t)
    for beat in (0, 2, 4, 6, 8, 10, 11.25):
        place(beat, kick, .31)

    rng = np.random.default_rng(144 + variation)
    t = _time(.15)
    for beat in (1, 3, 5, 7, 9, 11):
        brush = np.convolve(rng.standard_normal(len(t)), np.ones(10) / 10, mode="same")
        rim = .48 * np.sin(TAU * 322 * t) * np.exp(-43 * t)
        snare = (brush + rim) * np.exp(-24 * t) * (-np.expm1(-480 * t))
        place(beat + .025, snare, .28)

    # A quiet upward water-drop on the last hop into the camera.
    if variation == 0:
        t = _time(.14)
        droplet = np.sin(TAU * (335 * t + 3.2 * t ** 2 / .14 ** 2))
        place((seconds - 5) / BEAT + 11.60, droplet * np.exp(-23 * t) * (-np.expm1(-180 * t)), .13)

    track *= .80 / np.max(np.abs(track))
    pcm = track.astype(np.float32)
    pcm.setflags(write=False)
    return pcm


def soundtrack(seconds=5):
    """Return exactly the requested duration of mono, 48 kHz float32 PCM."""
    if type(seconds) is not int or not 1 <= seconds <= 300:
        raise ValueError("Duration must be an integer from 1 to 300 seconds")
    if seconds <= 5:
        return _phrase(seconds, 0)
    # A phrase lasts exactly twelve beats. Copy directly into the final PCM
    # buffer so even a five-minute score needs only one long allocation.
    pcm = np.empty(seconds * SAMPLE_RATE, dtype=np.float32)
    sequence = (1, 2, 3, 1, 3, 2)
    count, tail = divmod(seconds - 1, 5)
    length = 5 * SAMPLE_RATE
    for i in range(count):
        pcm[i * length:(i + 1) * length] = _phrase(5, sequence[i % len(sequence)])
    pcm[count * length:] = _phrase(tail + 1, 0)
    pcm.setflags(write=False)
    return pcm
