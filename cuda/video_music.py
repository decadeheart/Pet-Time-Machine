"""Original twelve-beat score for the paw dance and its close-up."""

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


@lru_cache(maxsize=1)
def soundtrack():
    """Return five seconds of mono, 48 kHz float32 PCM."""
    track = np.zeros(12 * round(BEAT * SAMPLE_RATE))

    def place(beat, sound, gain):
        start = round(beat * BEAT * SAMPLE_RATE)
        voice = (sound[:len(track) - start] * gain).copy()
        # Taper each note even if its tail crosses the loop boundary.
        release = min(len(voice), round(.018 * SAMPLE_RATE))
        voice[-release:] *= np.linspace(1, 0, release)
        track[start:start + len(voice)] += voice

    # A pair of answering phrases in D major. Push the eighth-note pickups
    # slightly late so the little steps have a lilt.
    melody = (
        (0, 74, .34), (.56, 78, .24), (1.5, 81, .32), (2.05, 78, .28),
        (2.76, 76, .22), (3.5, 74, .29),
        (4, 71, .34), (4.56, 74, .24), (5.5, 79, .32), (6.05, 78, .27),
        (6.76, 74, .23), (7.5, 71, .28),
        (8, 69, .33), (8.56, 73, .25), (9, 76, .31), (9.56, 78, .24),
        (10, 81, .32), (10.76, 78, .24), (11.25, 74, .36),
    )
    for beat, note, gain in melody:
        place(beat, _mallet(note), gain)
    for beat, note in ((0, 50), (1.55, 57), (2, 54), (3.5, 57),
                       (4, 43), (5.55, 50), (6, 47), (7.5, 50),
                       (8, 45), (9.5, 52), (10, 57), (11.25, 50)):
        place(beat, _bass(note), .28)

    # Pitched skin drum, then a brushed rim on the backbeat. A seeded
    # noise source keeps the brush texture repeatable between renders.
    t = _time(.23)
    kick = np.sin(TAU * (64 * t + 1.85 * (-np.expm1(-40 * t))))
    kick *= (-np.expm1(-600 * t)) * np.exp(-20 * t)
    for beat in (0, 2, 4, 6, 8, 10, 11.25):
        place(beat, kick, .31)

    rng = np.random.default_rng(144)
    t = _time(.15)
    for beat in (1, 3, 5, 7, 9, 11):
        brush = np.convolve(rng.standard_normal(len(t)), np.ones(10) / 10, mode="same")
        rim = .48 * np.sin(TAU * 322 * t) * np.exp(-43 * t)
        snare = (brush + rim) * np.exp(-24 * t) * (-np.expm1(-480 * t))
        place(beat + .025, snare, .28)

    # A quiet upward water-drop on the last hop into the camera.
    t = _time(.14)
    droplet = np.sin(TAU * (335 * t + 3.2 * t ** 2 / .14 ** 2))
    place(11.60, droplet * np.exp(-23 * t) * (-np.expm1(-180 * t)), .13)

    track *= .80 / np.max(np.abs(track))
    pcm = track.astype(np.float32)
    pcm.setflags(write=False)
    return pcm
