"""Turns a written chord progression, such as 'C, Dm, G7, C', into a path of notes.

Pitches are in semitones relative to the sample, which sounds at pitch 0. A path is given as
shapes, whose lowest note is always 0 like everywhere in the graph, plus the pitch of the bass.
"""
import itertools
import re

import numpy as np

LETTERS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
FIFTH = 7
QUALITIES = {
    (0, 4, 7): ('', 'maj', 'M'),
    (0, 3, 7): ('m', 'min', '-'),
    (0, 3, 6): ('dim', 'o', '°'),
    (0, 4, 8): ('aug', '+'),
    (0, 5, 7): ('sus', 'sus4'),
    (0, 2, 7): ('sus2',),
    (0, 7): ('5',),
    (0, 4, 7, 9): ('6', 'maj6', 'M6'),
    (0, 3, 7, 9): ('m6', 'min6', '-6'),
    (0, 4, 7, 10): ('7', 'dom7'),
    (0, 4, 7, 11): ('maj7', 'M7', 'Δ', 'Δ7'),
    (0, 3, 7, 10): ('m7', 'min7', '-7'),
    (0, 3, 7, 11): ('mM7', 'mmaj7', 'm(maj7)', 'min(maj7)'),
    (0, 3, 6, 10): ('m7b5', 'min7b5', '-7b5', 'ø', 'ø7'),
    (0, 3, 6, 9): ('dim7', 'o7', '°7'),
    (0, 4, 8, 10): ('aug7', '+7', '7#5'),
    (0, 4, 6, 10): ('7b5',),
    (0, 5, 7, 10): ('7sus4', '7sus'),
    (0, 2, 4, 7): ('add9', 'add2'),
    (0, 2, 3, 7): ('madd9', 'madd2'),
    (0, 2, 4, 7, 9): ('6/9', '69'),
    (0, 2, 4, 7, 10): ('9',),
    (0, 2, 4, 7, 11): ('maj9', 'M9'),
    (0, 2, 3, 7, 10): ('m9', 'min9', '-9'),
    (0, 1, 4, 7, 10): ('7b9',),
    (0, 3, 4, 7, 10): ('7#9',),
    (0, 2, 4, 7, 9, 10): ('13',),
}
SHAPES = { name: shape for shape, names in QUALITIES.items() for name in names }

BASS_RANGE = 9        # semitones that the lowest note may be away from the sample
MAX_SPAN = 24         # wider voicings are not considered
MAX_VOICINGS = 1500   # per chord; only the best ones, as every pair of neighbors is compared
HOLD = 0.6            # share of its time that a chord stays before moving on to the next
MIN_STEPS = 5         # per chord, so that even the shortest ones are really reached


class ProgressionError(ValueError):
    """The progression cannot be understood or played; the message is meant for the user."""


def parse_chord(name):
    """Returns {'name', 'root', 'tones', 'bass'}, with pitch classes from C = 0; bass may be None."""
    match = re.fullmatch(r'([A-Ga-g])([#b]*)(.*?)(?:/([A-Ga-g])([#b]*))?', name.replace('♯', '#').replace('♭', 'b'))
    if not match or match[3] not in SHAPES:
        raise ProgressionError(f'Unknown chord: {name}')

    def pitch_class(letter, accidentals):
        return (LETTERS[letter.upper()] + accidentals.count('#') - accidentals.count('b')) % 12

    root = pitch_class(match[1], match[2])
    bass = pitch_class(match[4], match[5]) if match[4] else None
    tones = { (root + i) % 12 for i in SHAPES[match[3]] }
    if bass is not None:
        tones.add(bass)
    return {'name': name[0].upper() + name[1:], 'root': root, 'tones': tones, 'bass': bass}


def parse_progression(text):
    """Chords separated by commas, spaces, bars, arrows or free-standing dashes."""
    names = [ n for n in re.split(r'->|[\s,;|→]+', text) if n.strip('-–—') ]
    if not names:
        raise ProgressionError('No chords given')
    return [ parse_chord(n) for n in names ]


def find_voicings(chord, n_notes, max_pitch, base_note):
    """Ways to play a chord, as rows of ascending pitches, and how awkward each of them is.

    All of its tones are always present, except that the plain fifth goes if there is no room.
    """
    root, tones, name = chord['root'], set(chord['tones']), chord['name']
    fifth = (root + FIFTH) % 12
    if len(tones) > n_notes and fifth != chord['bass']:
        tones.discard(fifth)
    if len(tones) > n_notes:
        raise ProgressionError(f'{name} needs at least {len(tones)} notes:\nstart with -n {len(tones)}')

    span = int(min(max_pitch, MAX_SPAN))
    found = []
    for bass in range(-BASS_RANGE, BASS_RANGE + 1):
        bass_class = (base_note + bass) % 12
        if bass_class not in tones or chord['bass'] not in (None, bass_class):
            continue
        above = [ i for i in range(span + 1) if (bass_class + i) % 12 in tones ]
        for rest in itertools.combinations_with_replacement(above, n_notes - 1):
            classes = [ (bass_class + i) % 12 for i in (0, *rest) ]
            if set(classes) == tones:
                gaps = np.diff((0, *rest))
                cost = (
                    0.05 * bass ** 2 # stay around the sample
                    + 3 * (chord['bass'] is None and bass_class != root) # root position is the clearest
                    + 4 * (gaps == 0).sum() # two voices on one note
                    + 2 * sum(classes.count(t) - 1 for t in tones - {root, fifth}) # doubled 3rds and 7ths stick out
                    + 0.5 * np.maximum(gaps - 9, 0).sum() # holes between voices
                )
                found.append((cost, [ bass + i for i in (0, *rest) ]))
    if not found:
        raise ProgressionError(f'{name} does not fit in a range\nof {max_pitch:g} semitones')
    found = sorted(found)[:MAX_VOICINGS]
    return np.array([ notes for _, notes in found ]), np.array([ cost for cost, _ in found ])


def voice_progression(chords, n_notes, max_pitch, base_note):
    """One row of pitches per chord, chosen together so that the notes move as little as possible."""
    options = {}
    for chord in chords:
        if chord['name'] not in options:
            options[chord['name']] = find_voicings(chord, n_notes, max_pitch, base_note)

    steps = [ options[chord['name']] for chord in chords ]
    total, came_from = steps[0][1], []
    for (before, _), (notes, cost) in zip(steps, steps[1:]):
        moves = sum((b[:, None] - n) ** 2 for b, n in zip(before.T, notes.T))
        reached = total[:, None] + moves
        came_from.append(reached.argmin(axis=0))
        total = reached.min(axis=0) + cost
    best = [int(total.argmin())]
    for back in reversed(came_from):
        best.append(int(back[best[-1]]))
    return np.array([ notes[i] for (notes, _), i in zip(steps, reversed(best)) ])


def build_path(chords, voicings, n_steps, glide):
    """Spreads the chords evenly over about n_steps, moving each note straight to its next one.

    Every chord is held exactly before moving on. Without glide, the notes in between are
    whole semitones as well. The shapes never span more than the wider of their two chords.
    """
    per_chord = max(MIN_STEPS, round(n_steps / len(chords)))
    n_hold = round(HOLD * per_chord)
    share = np.maximum(np.arange(per_chord) - n_hold + 1, 0) / (per_chord - n_hold + 1)
    following = np.concatenate([voicings[1:], voicings[-1:]]) # the last chord just stays
    notes = voicings[:, None] + share[:, None] * (following - voicings)[:, None]
    notes = notes.reshape(-1, voicings.shape[1])
    if not glide:
        notes = np.floor(notes + 0.5)

    labels = []
    for i, chord in enumerate(chords):
        moving = f'{chord["name"]} → {chords[min(i + 1, len(chords) - 1)]["name"]}'
        for step in range(per_chord):
            held = i == len(chords) - 1 or np.array_equal(notes[i * per_chord + step], voicings[i])
            labels.append(chord['name'] if held else moving)
    return {
        'chords': notes - notes[:, :1], 'bass': notes[:, 0], 'labels': labels,
        'stops': np.arange(len(chords)) * per_chord, # where each given chord starts
    }


def find_base_note(freqs, mags):
    """MIDI number of the note closest to the strongest partial of the sample."""
    return round(69 + 12 * np.log2(freqs[np.argmax(mags)] / 440))


def name_notes(pitches, base_note):
    return [ NOTE_NAMES[(base_note + round(float(p))) % 12] for p in pitches ]
