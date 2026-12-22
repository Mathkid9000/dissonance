import argparse
import colorsys
import hashlib
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Polygon
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
from scipy import ndimage

import process_overtones
from process_overtones import AIFF_FILE_PATH, calculate_dissonance, calculate_distance, load_aiff

MAX_PITCH = 12 # default range of pitches in semitones: 11 leaves out the octave, 24 is two octaves
N_NOTES = 4    # default number of notes in a chord
CACHE_PATH = './chord_regions_{}notes_{:g}.npz' # one per number of notes and range of pitches

INTERVALS = [
    'Unison', 'Minor 2nd', 'Major 2nd', 'Minor 3rd', 'Major 3rd', 'Fourth', 'Tritone',
    'Fifth', 'Minor 6th', 'Major 6th', 'Minor 7th', 'Major 7th', 'Octave',
]
TRIADS = {'Major': (0, 4, 7), 'Minor': (0, 3, 7), 'Dim': (0, 3, 6), 'Aug': (0, 4, 8)}
SUSPENDED = {'Sus': (0, 5, 7)} # sus4; sus2 is an inversion of it
SEVENTHS = {
    'Maj7': (0, 4, 7, 11), 'Dom7': (0, 4, 7, 10), 'Min7': (0, 3, 7, 10),
    'Min(maj7)': (0, 3, 7, 11), 'Half-dim7': (0, 3, 6, 10), 'Dim7': (0, 3, 6, 9),
}
TYPES = INTERVALS + list(TRIADS) + list(SUSPENDED) + list(SEVENTHS)
N_BASE = len(INTERVALS) + len(TRIADS) + len(SUSPENDED) # the types after these are the 7ths
OTHER = len(TYPES)

OTHER_COLOR = '#d4d4d2'
SUSPENDED_COLORS = ['#fff2a8'] # outside the color wheel, which the other base types fill
GRID = (240, 160)   # cells along dissonance, distance
OUTLINE_STEPS = 801 # distances at which the edges are searched for
SAMPLES = 84000     # chords per row of cells, for the colors
WORKERS = min(4, os.cpu_count() or 1)
MIN_SHARE = 0.01    # share of enabled types below which a cell is not labeled or broken down
MIN_LABEL_SHARE = 0.4

SAMPLE_RATE = 44100
GLIDE_RATE = 25     # chords per second of a progression with continuous pitches, which glides between them
TET_RATE = 4        # chords per second of one in 12-TET, where most of them repeat the chord before
TET_TOLERANCE = 0.03 # how much further than the closest 12-TET chord others may be, as a share of the graph


def build_type_table():
    """Type index for every set of semitones above the bass, as a bitmask of 0-12."""
    shapes = {}
    for name, shape in (TRIADS | SUSPENDED | SEVENTHS).items():
        for bass in shape: # inversions count as their parent chord
            shapes.setdefault(frozenset((n - bass) % 12 for n in shape), TYPES.index(name))

    table = np.full(1 << 13, OTHER)
    for mask in range(1, 1 << 13, 2): # the bass itself is always present
        pitches = { i for i in range(13) if mask >> i & 1 }
        if len(pitches) > 2: # a doubled octave does not change a chord, but {0, 12} is an octave
            pitches = { p % 12 for p in pitches }
        table[mask] = max(pitches) if len(pitches) <= 2 else shapes.get(frozenset(pitches), OTHER)
    return table


TYPE_TABLE = build_type_table()


def round_pitches(notes):
    return np.floor(np.asarray(notes) + 0.5).astype(int) # np.round would send 0.5 and 1.5 to 0 and 2


def count_distinct_pitches(notes):
    """Number of different semitones in each row of notes; 0 and 12 count as the same."""
    return (np.diff(np.sort(round_pitches(notes) % 12, axis=1), axis=1) > 0).sum(axis=1) + 1


def classify_chords(notes):
    """Index into TYPES (or OTHER) for each row of notes, rounded to semitones."""
    pitches = round_pitches(notes)
    pitches -= pitches.min(axis=1, keepdims=True)
    pitches = np.where(pitches > 12, (pitches - 1) % 12 + 1, pitches) # 14 is a second, 24 an octave
    return TYPE_TABLE[np.bitwise_or.reduce(1 << pitches, axis=1)]


# ---- geometry: which (dissonance, distance) points can be reached at all ----

def build_dissonance(max_pitch):
    """Returns a function giving process_overtones.calculate_dissonance for many chords at once.

    Dissonance is a sum over pairs of partials, so it splits into one term per note and one
    per pair of notes. Those are tabulated and interpolated instead of summed for each chord.
    Notes can go from 0 to max_pitch.
    """
    freqs, mags = load_aiff()
    # same partials and curve as calculate_dissonance; the check below fails if they drift apart
    peaks = np.flatnonzero((mags[1:-1] > mags[:-2]) & (mags[1:-1] >= mags[2:])) + 1
    peaks = peaks[np.argsort(mags[peaks])[-20:]]
    peaks = peaks[mags[peaks] > 0.675]
    f, a = freqs[peaks].astype(float), 10 ** ((mags[peaks].astype(float) - 1) * 80 / 20)
    amps = np.minimum.outer(a, a)

    def curve(f1, f2):
        x = 0.24 / (0.0207 * np.minimum(f1, f2) + 18.96) * np.abs(f1 - f2)
        return 5 * (np.exp(-3.51 * x) - np.exp(-5.75 * x))

    low_step, gap_step = 0.25, 0.005 # the table bends far less along the low note than along the gap
    lows = np.arange(0, max_pitch + low_step * 1.5, low_step)
    gaps = np.arange(0, max_pitch + gap_step * 1.5, gap_step)

    def tabulate(low):
        row = np.zeros(len(gaps))
        used = gaps <= max_pitch - low + 2 * low_step # higher notes are out of range
        base = f * 2 ** (low / 12)
        upper = base * 2 ** (gaps[used, None] / 12)
        row[used] = np.einsum('gij,ij->g', curve(base[None, :, None], upper[:, None, :]), amps)
        return row

    with ThreadPoolExecutor(WORKERS) as pool:
        pair_table = np.stack(list(pool.map(tabulate, lows)))
    note_table = pair_table[:, 0] / 2 # a note against itself counts each pair of partials twice

    def lookup(low, gap):
        i, j = low / low_step, gap / gap_step
        i0, j0 = i.astype(int), j.astype(int)
        i, j = i - i0, j - j0
        at = i0 * len(gaps) + j0
        flat = pair_table.ravel()
        top = flat[at] * (1 - j) + flat[at + 1] * j
        bottom = flat[at + len(gaps)] * (1 - j) + flat[at + len(gaps) + 1] * j
        return top * (1 - i) + bottom * i

    def dissonance(*gaps):
        total, notes = note_table[0], [np.zeros_like(gaps[0])]
        for i, gap in enumerate(gaps):
            # the new note against every lower one, whose gaps to it add up
            reach = 0
            for low, step in zip(reversed(notes), reversed(gaps[:i + 1])):
                reach = reach + step
                total = total + lookup(low, reach)
            notes.append(notes[-1] + gap)
            total = total + np.interp(notes[-1], lows, note_table)
        return total

    for chord in max_pitch * np.array([(0, 0, 0, 0), (0, 0.0025, 0.585, 1), (0, 0.325, 0.592, 0.858)]):
        exact = calculate_dissonance(*[ v for n in chord for v in (freqs * 2 ** (n / 12), mags) ])
        if abs(dissonance(*np.diff(chord)[:, None])[0] - exact) > 0.05:
            raise RuntimeError('build_dissonance no longer matches process_overtones.calculate_dissonance')
    return dissonance


# Distance is the mean of sqrt(gap). calculate_distance may cap gaps: those over the cap ("wide"
# ones) then all count the same. Without a cap, this is simply larger than any gap.
GAP_CAP = calculate_distance([0, 1000]) ** 2
ROOT_CAP = np.sqrt(GAP_CAP)


def check_distance(n_gaps, max_pitch):
    """The geometry below relies on the formula above, so make sure that it still holds."""
    for gaps in np.random.default_rng(0).dirichlet(np.ones(n_gaps), 50) * max_pitch:
        expected = np.sqrt(np.minimum(gaps, GAP_CAP)).mean()
        if abs(calculate_distance([0, *np.cumsum(gaps)]) - expected) > 1e-6:
            raise RuntimeError(
                'calculate_distance is no longer the mean of sqrt(gap), with or without a cap on the gap: '
                'the geometry in classify_chord.py has to be adapted to the new formula'
            )


def distance_range(n_wide, n_gaps, max_pitch):
    """Smallest and largest distance with this many wide gaps, or None if they do not fit."""
    spare = max_pitch - GAP_CAP * n_wide # semitones left for the other gaps
    if spare < 0 or (n_wide == n_gaps and spare == 0): # gaps of exactly the cap need not be wide
        return None
    n_free = n_gaps - n_wide
    widest = min(ROOT_CAP * n_free, np.sqrt(n_free * spare))
    return ROOT_CAP * n_wide / n_gaps, (ROOT_CAP * n_wide + widest) / n_gaps


def wide_combinations(n_gaps, max_pitch):
    """Every set of gaps that can be wide at the same time."""
    return [
        wide for n_wide in range(n_gaps + 1) if distance_range(n_wide, n_gaps, max_pitch)
        for wide in itertools.combinations(range(n_gaps), n_wide)
    ]


def n_coordinates(wide, n_gaps):
    """How many coordinates chords_at_distance needs.

    A fixed distance takes away one degree of freedom, except when every gap is wide: the
    distance is then always ROOT_CAP, and a whole volume of chords shares it.
    """
    return n_gaps if len(wide) == n_gaps else n_gaps - 1


def chords_at_distance(distance, wide, n_gaps, max_pitch, spot):
    """Maps coordinates from 0 to 1 onto every chord with this distance and these wide gaps.

    Returns the gaps and the density of chords there, if all notes are equally likely.
    Density is 0 where the distance is out of reach.
    """
    spot = iter(spot)
    gaps = [None] * n_gaps
    free = [ i for i in range(n_gaps) if i not in wide ]
    total = n_gaps * distance - ROOT_CAP * len(wide) # what the roots of the free gaps must add up to
    spare = max_pitch - GAP_CAP * len(wide)          # what their squares can add up to
    density = 1.0
    for n_left, i in zip(range(len(free), 0, -1), free):
        if n_left == 1:
            root = np.clip(total, 0, ROOT_CAP) # whatever remains
        else:
            # this root must leave a sum and range that the others can still make up
            half = np.sqrt(np.maximum((n_left - 1) * (n_left * spare - total ** 2), 0)) / n_left
            low = np.maximum(np.maximum(total - ROOT_CAP * (n_left - 1), 0), total / n_left - half)
            width = np.maximum(np.minimum(np.minimum(total, ROOT_CAP), total / n_left + half) - low, 0)
            root = np.maximum(low + next(spot) * width, 0)
            density = density * width
        gaps[i] = root ** 2
        total, spare = total - root, np.maximum(spare - root ** 2, 0)
        density = density * 2 * root
    for i in wide:
        extra = next(spot) * spare
        gaps[i] = GAP_CAP + extra
        density = density * spare
        spare = spare - extra
    lowest, highest = distance_range(len(wide), n_gaps, max_pitch)
    density = np.where((distance >= lowest - 1e-9) & (distance <= highest + 1e-9), density, 0)
    *gaps, density = np.broadcast_arrays(*gaps, density)
    return gaps, density


def find_outline(dissonance, distances, n_gaps, max_pitch):
    """Lowest and highest dissonance that any chord reaches at each distance.

    Chords of equal distance can be morphed into one another without changing it, and
    dissonance is continuous, so every value in between is reached too: the shape is
    exactly the area between these two curves.
    """
    fitting = wide_combinations(n_gaps, max_pitch)
    # a wider range has more dips to find, and so does each combination if there are only a few
    n_side = round(40 * max(1, max_pitch / 12) * max(1, np.sqrt(7 / len(fitting))))
    n_keep, n_steps = (12, 45) if n_gaps <= 3 else (24, 60)

    def make_seeds(n_coords, rng):
        if n_coords <= 2:
            side = np.linspace(0, 1, n_side ** 2 if n_coords == 1 else n_side)
            return np.stack([ c.ravel() for c in np.meshgrid(*[side] * n_coords) ])
        # too many coordinates for a grid; the extremes are often on an edge, so favor those
        seeds = rng.random((n_coords, 2 * n_side ** 2))
        return np.where(rng.random(seeds.shape) < 0.2, np.round(seeds), seeds)

    def search(job):
        """Lowest value of sign * dissonance at each distance, over chords with these wide gaps."""
        sign, wide = job
        rng = np.random.default_rng(0)
        best = np.full(len(distances), np.inf)
        lowest, highest = distance_range(len(wide), n_gaps, max_pitch)
        rows = np.flatnonzero((distances >= lowest - 1e-9) & (distances <= highest + 1e-9))
        all_wide = len(wide) == n_gaps # only a single distance, so it can be searched harder
        seeds = rng.random((n_gaps, 400000)) if all_wide else make_seeds(n_coordinates(wide, n_gaps), rng)
        r = np.arange(len(rows))

        def score(at, spots): # spots has shape (coordinates, distances, chords)
            return sign * dissonance(*chords_at_distance(distances[rows[at], None], wide, n_gaps, max_pitch, spots)[0])

        spots, values = [], []
        for part in np.array_split(r, len(rows) // 100 + 1): # in parts to save memory
            scores = score(part, seeds[:, None])
            top = np.argpartition(scores, n_keep, axis=1)[:, :n_keep]
            spots.append(seeds[:, top])
            values.append(np.take_along_axis(scores, top, axis=1))
        spots, values = np.concatenate(spots, axis=1), np.concatenate(values)

        radius = 1.5 / n_side
        for step in range(n_steps):
            if step % 9 == 4: # try what worked at the neighboring distances, in place of the worst
                for shift in (-1, 1):
                    near = np.clip(r + shift, 0, len(r) - 1)
                    k, worst = values.argmin(axis=1), values.argmax(axis=1)
                    trial_spots = spots[:, near, k[near]]
                    trial = score(r, trial_spots[:, :, None])[:, 0]
                    better = trial < values[r, worst]
                    spots[:, r[better], worst[better]] = trial_spots[:, better]
                    values[r[better], worst[better]] = trial[better]
            # sometimes moving a single coordinate follows the narrow creases of the curve
            only = rng.integers(0, len(spots) + 1, values.shape)
            moves = np.stack([ (only == i) | (only == len(spots)) for i in range(len(spots)) ])
            trial_spots = np.clip(spots + moves * rng.normal(0, radius, spots.shape), 0, 1)
            trial = score(r, trial_spots)
            better = trial < values
            spots, values = np.where(better, trial_spots, spots), np.where(better, trial, values)
            radius *= 0.87 ** (45 / n_steps)
        best[rows] = values.min(axis=1)
        return best

    jobs = [ (sign, wide) for sign in (1, -1) for wide in fitting ]
    with ThreadPoolExecutor(WORKERS) as pool:
        found = np.array(list(pool.map(search, jobs)))
    return found[:len(fitting)].min(axis=0), -found[len(fitting):].min(axis=0)


def to_cell(v, edges):
    return np.clip(((v - edges[0]) / (edges[-1] - edges[0]) * (len(edges) - 1)).astype(int), 0, len(edges) - 2)


def sample_mix(dissonance, x_edges, y_edges, n_gaps, max_pitch):
    """Share of each chord type, and of each pitch count, among all chords in every cell.

    Every row of cells gets equally many samples, so sparse distances are covered as well as
    crowded ones. Weighting by density keeps the shares as if all notes were equally likely.
    """
    n_cols, n_rows = len(x_edges) - 1, len(y_edges) - 1
    n_types, n_counts = len(TYPES) + 1, n_gaps + 1
    combinations = wide_combinations(n_gaps, max_pitch)
    n_samples = max(SAMPLES // 7, SAMPLES // len(combinations)) # for each combination

    def sample_row(row):
        rng = np.random.default_rng(row)
        types, counts = np.zeros(n_types * n_cols), np.zeros(n_counts * n_cols)
        for wide in combinations:
            if len(wide) < n_gaps:
                distance, *spot = rng.random((n_gaps, n_samples))
                height = y_edges[row + 1] - y_edges[row]
                distance = y_edges[row] + distance * height
                volume = n_gaps * height / n_samples # density is per unit of the sum of roots
            elif row == n_rows - 1: # all of these chords are at the very top
                distance, spot = ROOT_CAP, rng.random((n_gaps, 10 * n_samples))
                volume = 1 / (10 * n_samples)
            else:
                continue
            gaps, density = chords_at_distance(distance, wide, n_gaps, max_pitch, spot)
            density = density * volume
            ok = density > 0
            gaps, density = [ g[ok] for g in gaps ], density[ok]
            if not len(density):
                continue
            col = to_cell(dissonance(*gaps), x_edges)
            notes = np.cumsum([ np.zeros_like(gaps[0]), *gaps ], axis=0).T
            types += np.bincount(classify_chords(notes) * n_cols + col, density, len(types))
            counts += np.bincount((count_distinct_pitches(notes) - 1) * n_cols + col, density, len(counts))
        return types.reshape(n_types, n_cols), counts.reshape(n_counts, n_cols)

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(sample_row, range(n_rows)))

    mixes = []
    for layers in zip(*rows):
        layers = np.stack(layers, axis=2)
        total = layers.sum(axis=0)
        # slivers along the edge that no sample hit take the mix of the closest cell
        i, j = ndimage.distance_transform_edt(total == 0, return_distances=False, return_indices=True)
        mixes.append((layers / np.where(total > 0, total, 1))[:, i, j])
    return mixes


def load_region(max_pitch=MAX_PITCH, n_notes=N_NOTES):
    """Outline and chord mix of all chords of n_notes from 0 to max_pitch, computed once and then cached."""
    if n_notes < 3:
        raise ValueError('two notes only trace a line, not a region: use at least 3')
    cache_path = CACHE_PATH.format(n_notes, max_pitch)
    n_gaps = n_notes - 1
    check_distance(n_gaps, max_pitch)
    digest = hashlib.sha256()
    for path in (AIFF_FILE_PATH, process_overtones.__file__, __file__):
        with open(path, 'rb') as f:
            content = f.read()
        if path == __file__: # what follows this heading has no effect on the region
            content = content.rsplit(b'# ---- progressions', 1)[0]
        digest.update(content)
    key = digest.hexdigest() # any change to the sound or the code up to here recomputes the region

    if os.path.exists(cache_path):
        with np.load(cache_path) as saved:
            if str(saved['key']) == key:
                return { name: saved[name] for name in saved.files }

    print(f'Computing the region of {n_notes}-note chords for pitches 0-{max_pitch:g} (only needed after a change)...')
    dissonance = build_dissonance(max_pitch)
    max_distance = distance_range(0, n_gaps, max_pitch)[1]
    # each further wide gap comes within reach at these distances, where the edge jumps
    jumps = ROOT_CAP * np.arange(1, n_gaps + 1) / n_gaps
    jumps = np.concatenate([ jumps - 1e-7, jumps ])
    distances = np.linspace(0, max_distance, OUTLINE_STEPS)
    # where the range of pitches limits the distance, the gaps change ever faster towards the top
    near_top = max_distance * (1 - np.linspace(0, 0.3, 200) ** 2) if max_distance < ROOT_CAP else []
    distances = np.unique(np.concatenate([ distances, jumps[jumps <= max_distance], near_top ]))
    left, right = find_outline(dissonance, distances, n_gaps, max_pitch)
    x_edges = np.linspace(left.min(), right.max(), GRID[0] + 1)
    y_edges = np.linspace(0, max_distance, GRID[1] + 1)
    type_mix, pitch_mix = sample_mix(dissonance, x_edges, y_edges, n_gaps, max_pitch)
    freqs, mags = load_aiff() # kept for the sliders, as loading the sound is slow
    region = {
        'key': key, 'freqs': freqs, 'mags': mags, 'distances': distances, 'left': left, 'right': right,
        'x_edges': x_edges, 'y_edges': y_edges, 'type_mix': type_mix, 'pitch_mix': pitch_mix,
    }
    np.savez_compressed(cache_path, **region)
    return region


# ---- progressions: chords that follow a curve through the region ----

# imported down here because any change above this heading recomputes the cached regions
from matplotlib.widgets import TextBox

from chord_progression import (
    ProgressionError, build_path, find_base_note, name_notes, parse_progression, voice_progression,
)


def nearest_at_distance(gaps, distance, wide, max_pitch):
    """Moves a chord to this distance, with these gaps wide, by shifting all free roots equally."""
    free = np.array([ i not in wide for i in range(len(gaps)) ])
    moved = np.maximum(gaps, GAP_CAP)
    spare = max_pitch - GAP_CAP * len(wide)
    if free.any():
        roots = np.sqrt(np.minimum(gaps[free], GAP_CAP))
        mean = max(len(gaps) * distance - ROOT_CAP * len(wide), 0) / len(roots)
        offsets = roots - roots.mean()
        # pull the roots together as far as needed for no gap to be negative, over the cap or out of range
        limits = [(mean, -offsets.min()), (ROOT_CAP - mean, offsets.max()),
                  (np.sqrt(max(spare - len(roots) * mean ** 2, 0)), np.sqrt((offsets ** 2).sum()))]
        shrink = min([1.0] + [ max(room, 0) / size for room, size in limits if size > 1e-12 ])
        moved[free] = (mean + shrink * offsets) ** 2
        spare = max(spare - moved[free].sum(), 0)
    if wide:
        extra = moved[~free] - GAP_CAP
        moved[~free] = GAP_CAP + extra * min(1.0, spare / max(extra.sum(), 1e-12))
    return moved


def find_similar_chord(dissonance, target, previous, max_pitch, rng):
    """The chord at target (dissonance, distance) whose notes move the least from the previous one.

    Chords and the result are given as gaps. Going straight from one chord to another of the
    same distance, in terms of the roots of the gaps, keeps that distance. So this looks from
    the previous chord in many directions for the first point with the right dissonance.
    """
    goal, distance = target
    n_gaps = len(previous)
    previous_notes = np.cumsum(previous)
    steps = np.concatenate([[0], np.geomspace(1e-4, 1, 28)])
    best, best_move = None, np.inf
    closest, closest_miss = None, np.inf

    for wide in wide_combinations(n_gaps, max_pitch):
        lowest, highest = distance_range(len(wide), n_gaps, max_pitch)
        if not lowest - 1e-9 <= distance <= highest + 1e-9:
            continue
        free = np.array([ i not in wide for i in range(n_gaps) ])[:, None]
        start = nearest_at_distance(previous, distance, wide, max_pitch)
        for attempt in range(6):
            spot = rng.random((n_coordinates(wide, n_gaps), 150 * n_gaps))
            ends = np.array(chords_at_distance(distance, wide, n_gaps, max_pitch, spot)[0])
            a = np.where(free[:, 0], np.sqrt(start), start)[:, None]
            b = np.where(free, np.sqrt(ends), ends)

            def along(t, b): # t has shape (directions, ...)
                shape = (n_gaps, -1) + (1,) * (t.ndim - 1)
                point = a.reshape(shape) * (1 - t) + b.reshape(shape) * t
                return np.where(free.reshape(shape), point ** 2, point)

            def keep_nearest(b, low, high, miss_low, miss_high):
                """Pins down where dissonance meets the goal between low and high (Illinois method)."""
                nonlocal best, best_move
                for _ in range(8):
                    slope = miss_high - miss_low
                    middle = np.where(slope == 0, high, high - miss_high * (high - low) / np.where(slope == 0, 1, slope))
                    miss = dissonance(*along(middle, b)) - goal
                    passed = miss * miss_high <= 0
                    low, miss_low = np.where(passed, high, low), np.where(passed, miss_high, miss_low / 2)
                    high, miss_high = middle, miss
                found = along(high, b)
                moves = ((np.cumsum(found, axis=0) - previous_notes[:, None]) ** 2).sum(axis=0)
                k = moves.argmin()
                if moves[k] < best_move:
                    best, best_move = found[:, k], moves[k]
                return b[:, k], high[k]

            t = np.broadcast_to(steps, (ends.shape[1], len(steps)))
            points = along(t, b)
            miss = dissonance(*points) - goal
            i, j = np.unravel_index(np.abs(miss).argmin(), miss.shape)
            if abs(miss[i, j]) < closest_miss:
                closest, closest_miss = points[:, i, j], abs(miss[i, j])

            crossed = miss[:, :-1] * miss[:, 1:] <= 0
            hits = np.flatnonzero(crossed.any(axis=1))
            if len(hits):
                first = crossed[hits].argmax(axis=1)
                end, at = keep_nearest(b[:, hits], steps[first], steps[first + 1], miss[hits, first], miss[hits, first + 1])
                # then again in directions ever closer to the best one, around where it crossed
                for spread in (0.5, 0.2, 0.07, 0.02) if n_gaps > 2 else ():
                    near = end[:, None] + spread * (b - end[:, None])
                    low = np.full(b.shape[1], at * (1 - spread))
                    high = np.full(b.shape[1], min(at * (1 + spread), 1))
                    miss_low, miss_high = (dissonance(*along(t, near)) - goal for t in (low, high))
                    ok = miss_low * miss_high <= 0
                    if ok.any():
                        end, at = keep_nearest(near[:, ok], low[ok], high[ok], miss_low[ok], miss_high[ok])
                break
            start = points[:, i, j] # near the edge of the shape few chords fit: close in on them
    return closest if best is None else best


def follow_curve(dissonance, curve, max_pitch, n_notes, rng, report=lambda share: None):
    """Chords at each (dissonance, distance) of the curve, each as similar as possible to the last.

    The first one is the closest to a random chord. The lowest note is always 0.
    """
    n_gaps = n_notes - 1
    fitting = [
        wide for wide in wide_combinations(n_gaps, max_pitch)
        if distance_range(len(wide), n_gaps, max_pitch)[0] <= curve[0, 1] <= distance_range(len(wide), n_gaps, max_pitch)[1]
    ]
    wide = fitting[rng.integers(len(fitting))] if fitting else ()
    spot = rng.random((n_coordinates(wide, n_gaps), 1))
    gaps = np.array(chords_at_distance(curve[0, 1], wide, n_gaps, max_pitch, spot)[0])[:, 0]
    chords = []
    for i, target in enumerate(curve):
        gaps = find_similar_chord(dissonance, target, gaps, max_pitch, rng)
        chords.append(np.concatenate([[0], np.cumsum(gaps)]))
        report((i + 1) / len(curve))
    return np.minimum(chords, max_pitch)


def follow_curve_12tet(dissonance, curve, max_pitch, n_notes, scale, rng):
    """Like follow_curve, but in whole semitones.

    Those chords are scattered over the graph, so any that is about as close to the curve as
    the closest one will do. scale is the size of the graph, to weigh its axes equally.
    """
    chords = np.array(list(itertools.combinations_with_replacement(range(int(max_pitch) + 1), n_notes - 1)), dtype=float)
    chords = np.column_stack([np.zeros(len(chords)), chords])
    gaps = np.diff(chords, axis=1).T
    places = np.column_stack([
        np.concatenate([ dissonance(*part) for part in np.array_split(gaps, len(chords) // 100000 + 1, axis=1) ]),
        np.sqrt(np.minimum(gaps, GAP_CAP)).mean(axis=0),
    ])
    path = []
    for target in curve:
        miss = np.hypot(*((places - target) / scale).T)
        near = np.flatnonzero(miss <= miss.min() + TET_TOLERANCE)
        if path:
            moves = ((chords[near] - chords[path[-1]]) ** 2).sum(axis=1)
            path.append(near[np.argmin(moves + miss[near])]) # moves are whole numbers, so miss only settles ties
        else:
            path.append(rng.choice(near))
    return chords[path]


def synthesize(chords, length, glide, freqs, mags):
    """Sound of the chords spread over length seconds, with the partials that main plays."""
    peaks = np.flatnonzero((mags[1:-1] > mags[:-2]) & (mags[1:-1] >= mags[2:])) + 1
    peaks = peaks[np.argsort(mags[peaks])[-20:]]
    amps = 10 ** ((mags[peaks].astype(float) - 1) * 80 / 20)
    share = np.linspace(0, 1, int(length * SAMPLE_RATE), endpoint=False)

    def voice(pitches):
        if glide:
            pitch = np.interp(share * (len(pitches) - 1), np.arange(len(pitches)), pitches)
        else:
            pitch = pitches[(share * len(pitches)).astype(int)]
        ratio = 2 ** (pitch / 12)
        phase = 2 * np.pi * np.cumsum(ratio) / SAMPLE_RATE # stays continuous when the pitch changes
        wave = np.zeros(len(share))
        for freq, amp in zip(freqs[peaks], amps):
            wave += amp * np.sin(freq * phase) * (freq * ratio < SAMPLE_RATE / 2)
        return wave / amps.sum()

    with ThreadPoolExecutor(WORKERS) as pool:
        wave = 0.4 * sum(pool.map(voice, chords.T)) / chords.shape[1]
    fade = np.minimum(1, np.arange(len(wave)) / (0.02 * SAMPLE_RATE))
    return (wave * fade * fade[::-1]).astype(np.float32)


class Player:
    """Plays a sound once and knows how far it is."""

    def __init__(self, sound):
        self.sound, self.sent = sound, 0
        # a large buffer, as drawing the window would otherwise interrupt the sound
        self.stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, latency='high', callback=self.fill)
        self.stream.start()

    def fill(self, out, frames, time, status):
        part = self.sound[self.sent:self.sent + frames]
        out[:len(part), 0], out[len(part):, 0] = part, 0
        self.sent += frames

    def position(self): # from 0 to 1; what was sent is only heard after the latency
        return min(max(self.sent - self.stream.latency * SAMPLE_RATE, 0) / len(self.sound), 1)

    def stop(self):
        self.stream.close()


# ---- display ----
ZOOM_STEP = 1.25    # per notch of the mouse wheel
MAX_ZOOM = 40


class ChordBox(TextBox):
    """A TextBox that calls redraw where the original draws the whole figure, which is slow."""

    redraw = None

    def call_with_redraw(self, method):
        canvas = self.ax.figure.canvas
        canvas.draw = self.redraw # hides the method of the class until deleted again
        try:
            method()
        finally:
            del canvas.draw

    def _rendercursor(self):
        self.call_with_redraw(super()._rendercursor)

    def stop_typing(self):
        if self.capturekeystrokes: # the original also redraws on every click elsewhere
            eventson, self.eventson = self.eventson, False
            self.call_with_redraw(super().stop_typing)
            self.eventson = eventson
            if eventson: # only now, as submitting may need the real draw
                self._observers.process('submit', self.text)


def build_colors():
    """One color per type: intervals and triads run around the color wheel, 7ths are pastels."""
    n_wheel = len(INTERVALS) + len(TRIADS)
    colors = [
        colorsys.hsv_to_rgb(0.9 * i / (n_wheel - 1), 0.85, 0.95 if i % 2 == 0 else 0.72) for i in range(n_wheel)
    ]
    colors += [ to_rgb(c) for c in SUSPENDED_COLORS ]
    colors += [ colorsys.hsv_to_rgb((i + 0.5) / len(SEVENTHS), 0.38, 0.95) for i in range(len(SEVENTHS)) ]
    return np.array(colors)


def color_dots(ax, points, chords):
    """Colors a plotted line of dots by chord type; chords are its 'a,b,c,d' keys, in order.

    Unnamed chords turn gray. Named ones are drawn again on top so that the gray majority
    does not bury them; points itself keeps every dot, so picking still works on it.
    """
    chords = list(chords)
    notes = np.array(','.join(chords).split(','), dtype=float).reshape(len(chords), -1)
    types = classify_chords(notes)
    x, y = points.get_data(orig=False)
    points.set_color(OTHER_COLOR)
    for i, color in enumerate(build_colors()):
        of_type = types == i
        ax.plot(x[of_type], y[of_type], marker=points.get_marker(), ms=points.get_markersize(), ls='none', color=color)


def graph_chord_regions(max_pitch=MAX_PITCH, n_notes=N_NOTES, progression=''):
    """Shows main's dissonance graph as one filled shape, colored by its mix of chords.

    The outline is that of every possible chord of n_notes from 0 to max_pitch, not of a list
    of samples.
    Intervals of over an octave are named like the ones within it, so 14 is a major 2nd.
    A cell's color is the sum of (portion of type) * (color of type) over the named chords
    in it, faded towards gray by the share of chords that are unnamed or turned off.
    A checkbox switches to blending by the number of distinct rounded pitches instead.
    Clicking a legend entry turns that type off or on; right-clicking shows only that type.
    As in main, one slider per note moves a crosshair to the chord they make up.
    The small copy of the shape zooms with the mouse wheel and moves by dragging with the right button.
    A curve drawn on the small copy of the shape can be rendered into a chord progression.
    Chords can also be typed (or given as progression), e.g. 'C, Dm, G7, C': the path then
    passes exactly through each of them, and is transposed to sound at their real pitch.
    """
    region = load_region(max_pitch, n_notes)
    x_edges, y_edges = region['x_edges'], region['y_edges']
    distances, left, right = region['distances'], region['left'], region['right']

    def is_inside(x, y):
        return (np.interp(y, distances, left) <= x) & (x <= np.interp(y, distances, right)) & (0 <= y) & (y <= distances[-1])

    centers = np.meshgrid((x_edges[1:] + x_edges[:-1]) / 2, (y_edges[1:] + y_edges[:-1]) / 2, indexing='ij')
    shape = is_inside(*centers)

    hidden = set() # names of the types that are turned off in the legend

    def build_view(title, names, colors, layers, has_other):
        enabled = np.array([ n not in hidden for n in names ])
        layers = layers * enabled[:, None, None]
        included = layers.sum(axis=0)
        portions = layers / np.maximum(included, 1e-12)
        blend = np.tensordot(portions, colors, axes=(0, 0))
        rgb = blend * included[..., None] + np.array(to_rgb(OTHER_COLOR)) * (1 - included[..., None])
        return {
            'title': title, 'names': names, 'colors': colors, 'has_other': has_other,
            'any_hidden': not enabled.all(),
            'layers': layers, 'included': included, 'portions': portions,
            'image': rgb.transpose(1, 0, 2),
        }

    colors, type_mix = build_colors(), region['type_mix']
    suffix = f'({n_notes} notes, pitches 0–{max_pitch:g})'

    def make_view(title, names, colors, layers, has_other):
        possible = np.flatnonzero(layers.any(axis=(1, 2))) # e.g. three notes never form a 7th
        return title, [ names[i] for i in possible ], colors[possible], layers[possible], has_other

    type_title = f'Mix of chord types by dissonance and distance {suffix}'
    base_view = make_view(type_title, TYPES[:N_BASE], colors[:N_BASE], type_mix[:N_BASE], True)
    sevenths_view = make_view(type_title, TYPES, colors, type_mix[:OTHER], True)
    pitch_view = make_view(
        f'Number of distinct rounded pitches by dissonance and distance {suffix}',
        [ f'{n} pitch' + 'es' * (n > 1) for n in range(1, n_notes + 1) ],
        plt.get_cmap('viridis')(np.linspace(0, 1, n_notes))[:, :3], region['pitch_mix'], False,
    )
    current = build_view(*base_view)

    fig, ax = plt.subplots(figsize=(15, 8))
    fig.subplots_adjust(left=0.05, right=0.625, top=0.94, bottom=0.27)
    fig.canvas.manager.set_window_title('Chord types')
    ax.set_xlabel('Dissonance')
    ax.set_ylabel('Distance')
    ax.grid(True, color='#e6e6e4', lw=0.6)
    ax.set_axisbelow(True)

    artist = ax.imshow(
        current['image'], extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
        origin='lower', aspect='auto', interpolation='nearest', zorder=2,
    )
    # cells are cut off exactly at the edge of the shape
    outline = Polygon(
        np.concatenate([ np.column_stack([left, distances]), np.column_stack([right, distances])[::-1] ]),
        fill=False, ec='#6b6b68', lw=0.6, zorder=2.5,
    )
    ax.add_patch(outline)
    artist.set_clip_path(outline)
    ax.set_xlim(x_edges[0] - 0.4, x_edges[-1] + 0.4)
    ax.set_ylim(y_edges[0] - 0.04, y_edges[-1] + 0.04)

    mini = fig.add_axes((0.785, 0.55, 0.2, 0.39), xticks=[], yticks=[])
    mini.set_title('Chord progression', fontsize=11)
    mini.set_navigate(False) # so that zooming with the toolbar does not get in the way of drawing
    mini_artist = mini.imshow(
        current['image'], extent=artist.get_extent(), origin='lower', aspect='auto', interpolation='nearest', alpha=0.6,
    )
    mini_outline = Polygon(outline.get_xy(), fill=False, ec='#6b6b68', lw=0.6)
    mini.add_patch(mini_outline)
    mini_artist.set_clip_path(mini_outline)
    mini.set_xlim(ax.get_xlim())
    mini.set_ylim(ax.get_ylim())
    mini_full = np.array([mini.get_xlim(), mini.get_ylim()]) # the view when zoomed out
    fig.text(0.885, 0.543, 'Scroll: zoom   Right-drag: move', fontsize=8, color='#6b6b68', ha='center', va='top')

    region_labels = []

    def draw_view(view):
        artist.set_data(view['image'])
        mini_artist.set_data(view['image'])
        ax.set_title(view['title'])
        handles = [ Patch(color=c, label=n) for c, n in zip(view['colors'], view['names']) ]
        if view['has_other'] or view['any_hidden']:
            handles.append(Patch(color=OTHER_COLOR, label='Not enabled' if view['any_hidden'] else 'Unnamed chords'))
        legend = ax.legend(
            handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0, frameon=False, fontsize=9,
            title='Click: on/off\nRight-click: only this', title_fontsize=8, alignment='left',
        )
        for name, patch, text in zip(view['names'], legend.get_patches(), legend.get_texts()):
            if name in hidden:
                patch.set_alpha(0.15)
                text.set_alpha(0.35)

        while region_labels:
            region_labels.pop().remove()

        # name each type where it dominates the most, skipping spots that would collide
        # (the last term settles ties when a single type is enabled)
        present = np.clip(view['included'] / MIN_SHARE, 0, 1)
        dominance = view['portions'] * present + 1e-3 * view['layers']
        scores = ndimage.uniform_filter(dominance * shape, (0, 9, 9))
        placed = []
        for i in np.argsort(-scores.max(axis=(1, 2))):
            cx, cy = np.unravel_index(scores[i].argmax(), GRID)
            if scores[i, cx, cy] < MIN_LABEL_SHARE:
                break
            if any(abs(cx - px) < 24 and abs(cy - py) < 7 for px, py in placed):
                continue
            placed.append((cx, cy))
            region_labels.append(ax.text(
                x_edges[cx:cx + 2].mean(), y_edges[cy:cy + 2].mean(), view['names'][i],
                ha='center', va='center', fontsize=7.5, color='#1a1a19', zorder=3,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8),
            ))
        fig.canvas.draw_idle()

    # The crosshair, sliders and tooltip are animated: they are drawn over a saved copy of the
    # figure, so that using them never redraws the plot.
    cross_x = ax.axvline(0, color='black', lw=1.2, zorder=4, animated=True)
    cross_y = ax.axhline(0, color='black', lw=1.2, zorder=4, animated=True)
    readout = fig.text(0.05, 0.018, '', fontsize=10, animated=True)
    sliders = []
    row = 0.144 / max(n_notes, 4) # sliders share the space under the graph
    for i in range(n_notes):
        slider_ax = fig.add_axes((0.09, 0.195 - row * (i + 1) + 0.006, 0.49, row - 0.006), animated=True)
        slider = Slider(slider_ax, f'Note {i + 1}', 0, max_pitch, valinit=0, valstep=0.001, valfmt='%.3f')
        slider.drawon = False
        sliders.append(slider)

    def move_crosshair():
        notes = [ float(s.val) for s in sliders ]
        tones = [ v for n in notes for v in (region['freqs'] * 2 ** (n / 12), region['mags']) ]
        x, y = calculate_dissonance(*tones), calculate_distance(notes)
        cross_x.set_xdata([x, x])
        cross_y.set_ydata([y, y])
        readout.set_text(f'Sliders: dissonance {x:.2f}, distance {y:.2f}')

    tooltip = ax.annotate(
        '', xy=(0, 0), xytext=(12, 12), textcoords='offset points', fontsize=9, zorder=5,
        bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='#8a8a86'), visible=False, animated=True,
    )

    def add_mini_line(**style):
        return mini.plot([], [], animated=True, **style)[0]

    curve_halo = add_mini_line(color='white', lw=4.5)
    curve_line = add_mini_line(color='#1a1a19', lw=1.8)
    chord_dots = add_mini_line(color='#1a1a19', ls='none', marker='o', ms=4, mfc='white') # where 12-TET chords really are
    start_mark = add_mini_line(ls='none', marker='o', ms=9, mfc='#1f9d55', mec='white')
    end_mark = add_mini_line(ls='none', marker='s', ms=8, mfc='#c8322b', mec='white')
    playhead = add_mini_line(ls='none', marker='o', ms=11, mfc='#ffd21f', mec='#1a1a19', mew=1.5)
    mini_lines = (curve_halo, curve_line, chord_dots, start_mark, end_mark, playhead)
    status = fig.text(0.785, 0.215, '', fontsize=9, va='top', linespacing=1.5, animated=True)

    pitch_ax = fig.add_axes((0.78, 0.45, 0.2, 0.08), frameon=False)
    pitch_mode = RadioButtons(pitch_ax, ['Continuous pitches', '12-TET (whole semitones)'])
    length_slider = Slider(
        fig.add_axes((0.835, 0.4, 0.105, 0.035), animated=True), 'Length', 2, 60, valinit=10, valstep=1, valfmt='%d s',
    )
    render_button = Button(fig.add_axes((0.785, 0.32, 0.095, 0.055), animated=True), 'Render')
    play_button = Button(fig.add_axes((0.89, 0.32, 0.095, 0.055), animated=True), 'Play')
    chord_box = ChordBox(fig.add_axes((0.785, 0.235, 0.2, 0.04), animated=True), '')
    chord_box.label.set(text='Or type chords, e.g. C, Dm, G7, C (Enter)', x=0, y=1.12, ha='left', va='bottom', fontsize=9)
    chord_box.text_disp.set_clip_on(True)
    for widget in (length_slider, render_button, play_button, chord_box):
        widget.drawon = False
    background = None

    def draw_overlay():
        for artist in (cross_x, cross_y, tooltip):
            ax.draw_artist(artist)
        for artist in mini_lines:
            mini.draw_artist(artist)
        widgets = (*sliders, length_slider, render_button, play_button, chord_box)
        for artist in (readout, status, *(w.ax for w in widgets)):
            fig.draw_artist(artist)

    def refresh_overlay():
        if background is not None:
            fig.canvas.restore_region(background)
            draw_overlay()
            fig.canvas.blit(fig.bbox)

    chord_box.redraw = refresh_overlay

    def on_draw(_):
        nonlocal background
        if not fig.canvas.is_saving(): # a saved image can have another size
            background = fig.canvas.copy_from_bbox(fig.bbox)
        draw_overlay()

    def on_slide(_):
        move_crosshair()
        refresh_overlay()

    hovered = None

    def on_hover(event):
        nonlocal hovered
        if background is None:
            return
        if event.inaxes is not hovered: # buttons light up
            hovered = event.inaxes
            refresh_overlay()
        inside = event.inaxes is ax and is_inside(event.xdata, event.ydata)
        if not inside and not tooltip.get_visible():
            return

        tooltip.set_visible(bool(inside))
        if inside:
            i, j = to_cell(np.array(event.xdata), x_edges), to_cell(np.array(event.ydata), y_edges)
            included = current['included'][i, j]
            lines = []
            if included >= MIN_SHARE / 10:
                portions = current['portions'][:, i, j]
                top = [ k for k in np.argsort(-portions)[:5] if portions[k] >= 0.01 ]
                lines += [ f'{current["names"][k]}: {portions[k]:.0%}' for k in top ]
                if current['has_other'] or current['any_hidden']:
                    group = 'enabled types' if current['any_hidden'] else 'named chords'
                    lines.append(f'({group} are {included:.0%} of all here)')
            else:
                lines.append('No enabled types here' if current['any_hidden'] else 'No named chords here')
            lines.append(f'dissonance {event.xdata:.1f}, distance {event.ydata:.2f}')

            # flip the tooltip near the right and top edges
            px, py = ax.transAxes.inverted().transform((event.x, event.y))
            tooltip.set_position((-12 if px > 0.7 else 12, -12 if py > 0.75 else 12))
            tooltip.set_ha('right' if px > 0.7 else 'left')
            tooltip.set_va('top' if py > 0.75 else 'bottom')
            tooltip.xy = (event.xdata, event.ydata)
            tooltip.set_text('\n'.join(lines))
        refresh_overlay()

    check_ax = fig.add_axes((0.63, 0.02, 0.15, 0.1), frameon=False)
    checkbox = CheckButtons(check_ax, ['Show 7ths', 'Color by pitch count'], [False, False])

    def update_view(_=None):
        nonlocal current
        show_sevenths, by_pitch_count = checkbox.get_status()
        if by_pitch_count: # 7ths make no difference here
            view = pitch_view
        else:
            view = sevenths_view if show_sevenths else base_view
        current = build_view(*view)
        tooltip.set_visible(False)
        draw_view(current)

    def on_click(event):
        if event.button not in (1, 3):
            return
        legend = ax.get_legend()
        for name, patch, text in zip(current['names'], legend.get_patches(), legend.get_texts()):
            swatch, label = patch.get_window_extent(), text.get_window_extent()
            if not (swatch.x0 <= event.x <= label.x1 and label.y0 - 2 <= event.y <= label.y1 + 2):
                continue
            if event.button == 1:
                hidden.symmetric_difference_update({name})
            else:
                others = set(TYPES if current['has_other'] else current['names']) - {name}
                if others <= hidden and name not in hidden: # already the only one: show all again
                    hidden.difference_update(others)
                else:
                    hidden.update(others)
                    hidden.discard(name)
            update_view()
            return

    # Chord progression: draw a curve, render it on another thread, play it. The timer runs
    # during the last two, as only this thread may touch the figure.
    drawn = []        # points of the curve, on screen while drawing
    is_drawing = False
    grabbed = None    # mouse position and view of the minimap when the right button went down
    curve = None      # those points in dissonance and distance
    typed = ''        # the text that was last entered, unless a curve was drawn since
    typed_chords = None # its chords, if they could be understood
    base_note = find_base_note(region['freqs'], region['mags'])
    job = None        # the render that is running
    rendered = None   # its result
    player = None
    progress = 0.0
    dissonance = None # its tables are only built once needed
    renderer = ThreadPoolExecutor(1)
    timer = fig.canvas.new_timer(interval=40)

    def resample(n):
        """n points spread evenly along the curve, as it looks on the minimap."""
        pixels = mini.transData.transform(curve)
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pixels, axis=0).T))])
        points = np.column_stack([ np.interp(np.linspace(0, along[-1], n), along, v) for v in curve.T ])
        return snap(points)

    def snap(points):
        x, y = points.T
        y = np.clip(y, 0, distances[-1])
        return np.column_stack([np.clip(x, np.interp(y, distances, left), np.interp(y, distances, right)), y])

    def stop_playing():
        nonlocal player
        if player is not None:
            player.stop()
            player = None
        timer.stop()
        play_button.label.set_text('Play')
        playhead.set_data([], [])

    def discard_render():
        nonlocal job, rendered
        stop_playing()
        job = rendered = None
        chord_dots.set_data([], [])
        ready = curve is not None or typed_chords is not None
        status.set_text('Click Render to compute the chords.' if ready else 'Draw a curve on the shape above,\nfrom start to end.')
        refresh_overlay()

    def show_curve(points):
        for line in (curve_halo, curve_line):
            line.set_data(*points.T)
        start_mark.set_data(*points[:1].T)
        end_mark.set_data(*(points[-1:].T if len(points) > 1 else ([], [])))

    def draw_curve():
        nonlocal curve
        curve = snap(mini.transData.inverted().transform(drawn))
        show_curve(curve)

    def clear_curve():
        nonlocal curve
        curve = None
        for line in mini_lines:
            line.set_data([], [])

    def on_press(event):
        nonlocal is_drawing, typed, typed_chords
        if event.inaxes is mini and event.button == 1 and grabbed is None:
            is_drawing = True
            typed, typed_chords = '', None # the curve takes the place of typed chords
            chord_box.text_disp.set_text('')
            drawn[:] = [(event.x, event.y)]
            draw_curve()
            discard_render()

    def set_mini_view(view):
        """Shows this part of the shape, moved to stay within the full view, redrawing only the minimap."""
        nonlocal background
        view = view + np.maximum(mini_full[:, :1] - view[:, :1], 0) + np.minimum(mini_full[:, 1:] - view[:, 1:], 0)
        mini.set_xlim(view[0])
        mini.set_ylim(view[1])
        if background is None:
            return
        fig.canvas.restore_region(background)
        mini.title.set_visible(False) # already there, and drawing text over itself makes it bolder
        fig.draw_artist(mini)
        mini.title.set_visible(True)
        background = fig.canvas.copy_from_bbox(fig.bbox)
        refresh_overlay()

    def on_scroll(event):
        if event.inaxes is not mini or is_drawing or grabbed is not None:
            return
        view = np.array([mini.get_xlim(), mini.get_ylim()])
        size, full = np.ptp(view, axis=1), np.ptp(mini_full, axis=1)
        scale = np.clip(size[0] / full[0] * ZOOM_STEP ** -event.step, 1 / MAX_ZOOM, 1) * full[0] / size[0]
        mouse = np.array([[event.xdata], [event.ydata]]) # stays in place
        set_mini_view(mouse + (view - mouse) * scale)

    def on_grab(event):
        nonlocal grabbed
        if event.name == 'button_release_event':
            if event.button == 3:
                grabbed = None
        elif event.name == 'motion_notify_event':
            if grabbed is not None:
                pixels, view = grabbed
                moved = (np.array([event.x, event.y]) - pixels) / mini.bbox.size
                set_mini_view(view - (moved * np.ptp(view, axis=1))[:, None])
        elif event.inaxes is mini and event.button == 3 and not is_drawing:
            grabbed = np.array([event.x, event.y]), np.array([mini.get_xlim(), mini.get_ylim()])

    def on_drag(event):
        if is_drawing and np.hypot(event.x - drawn[-1][0], event.y - drawn[-1][1]) >= 2:
            drawn.append((event.x, event.y))
            draw_curve()
            refresh_overlay()

    def on_release(event):
        nonlocal is_drawing
        if not is_drawing or event.button != 1:
            return
        is_drawing = False
        if len(np.unique(curve, axis=0)) < 2: # a click, or a drag that stayed on one point of the edge
            clear_curve()
            discard_render()

    def on_chords(text):
        nonlocal typed, typed_chords
        text = text.strip()
        if text == typed: # leaving the box also submits it
            return
        typed, typed_chords = text, None
        clear_curve()
        discard_render()
        if not text:
            return
        try:
            typed_chords = parse_progression(text)
        except ProgressionError as error:
            status.set_text(str(error))
            refresh_overlay()
        else:
            on_render(None)

    def render_typed(chords, glide, length):
        nonlocal dissonance
        voicings = voice_progression(chords, n_notes, max_pitch, base_note)
        if dissonance is None:
            dissonance = build_dissonance(max_pitch)
        path = build_path(chords, voicings, length * (GLIDE_RATE if glide else TET_RATE), glide)
        shapes = path['chords']
        places = np.array([dissonance(*np.diff(shapes, axis=1).T), [ calculate_distance(c) for c in shapes ]])
        return {
            **path, 'points': places.T, 'glide': glide, 'places': places[:, path['stops']],
            'sound': synthesize(shapes + path['bass'][:, None], length, glide, region['freqs'], region['mags']),
        }

    def render(points, glide, length):
        nonlocal dissonance, progress
        if dissonance is None:
            dissonance = build_dissonance(max_pitch)
        rng = np.random.default_rng()
        if glide:
            def report(share):
                nonlocal progress
                progress = share
            chords = follow_curve(dissonance, points, max_pitch, n_notes, rng, report)
        else:
            scale = (x_edges[-1] - x_edges[0], y_edges[-1] - y_edges[0])
            chords = follow_curve_12tet(dissonance, points, max_pitch, n_notes, scale, rng)
        return {
            'points': points, 'chords': chords, 'glide': glide,
            'places': np.array([dissonance(*np.diff(chords, axis=1).T), [ calculate_distance(c) for c in chords ]]),
            'sound': synthesize(chords, length, glide, region['freqs'], region['mags']),
        }

    def on_render(_):
        nonlocal job, progress
        if (curve is None and typed_chords is None) or job is not None:
            return
        discard_render()
        glide = pitch_mode.value_selected.startswith('Continuous')
        length = length_slider.val
        progress = 0.0
        if typed_chords is not None:
            job = renderer.submit(render_typed, typed_chords, glide, length)
        else:
            job = renderer.submit(render, resample(int(length * (GLIDE_RATE if glide else TET_RATE)) + 1), glide, length)
        status.set_text('Rendering...')
        refresh_overlay()
        timer.start()

    def on_play(_):
        nonlocal player
        if player is not None:
            stop_playing()
        elif rendered is not None:
            try:
                player = Player(rendered['sound'])
            except sd.PortAudioError as error:
                status.set_text(f'Cannot play sound:\n{error}')
            else:
                play_button.label.set_text('Stop')
                timer.start()
        refresh_overlay()

    def show_chord(share):
        """Moves the playhead, sliders and crosshair to this moment of the progression."""
        points, chords = rendered['points'], rendered['chords']
        at = share * (len(points) - 1)
        playhead.set_data(*[ [np.interp(at, np.arange(len(points)), v)] for v in points.T ])
        if rendered['glide']:
            chord = np.array([ np.interp(at, np.arange(len(chords)), v) for v in chords.T ])
        else:
            chord = chords[min(int(share * len(chords)), len(chords) - 1)]
        for slider, note in zip(sliders, chord):
            slider.eventson = False
            slider.set_val(note)
            slider.eventson = True
        move_crosshair()
        if 'labels' in rendered:
            step = min(int(share * len(chords)), len(chords) - 1)
            notes = name_notes(chords[step] + rendered['bass'][step], base_note)
            status.set_text(f'{rendered["labels"][step]}\n' + '   '.join(notes))
            return
        kind = classify_chords(chord[None])[0]
        name = 'unnamed chord' if kind == OTHER else TYPES[kind]
        status.set_text(f'{name}\n' + '   '.join(f'{n:.2f}' if rendered['glide'] else f'{n:.0f}' for n in chord))

    def on_tick():
        nonlocal job, rendered
        if job is not None:
            if job.done():
                finished, job = job, None
                timer.stop()
                try:
                    rendered = finished.result()
                except ProgressionError as error:
                    status.set_text(str(error))
                    refresh_overlay()
                    return
                except Exception as error: # nothing else would show it
                    status.set_text(f'Rendering failed:\n{error}')
                    refresh_overlay()
                    raise
                is_typed = 'labels' in rendered
                if is_typed:
                    show_curve(rendered['points'])
                if is_typed or not rendered['glide']:
                    chord_dots.set_data(*rendered['places'])
                n_chords = 1 + np.any(np.diff(rendered['chords'], axis=0), axis=1).sum()
                if is_typed:
                    status.set_text('Ready to play. White dots are your chords.')
                else:
                    status.set_text('Ready to play.' + ('' if rendered['glide'] else f' {n_chords} chords (white dots).'))
            else:
                status.set_text(f'Rendering... {progress:.0%}' if progress else 'Rendering...')
        elif player is not None:
            share = player.position()
            show_chord(share)
            if share >= 1:
                stop_playing()
        refresh_overlay()

    def on_close(_):
        nonlocal job
        job = None
        stop_playing()
        renderer.shutdown(wait=False, cancel_futures=True)

    def on_setting(_): # a render only fits the settings it was made with
        discard_render()
        fig.canvas.draw_idle()

    timer.add_callback(on_tick)
    pitch_mode.on_clicked(on_setting)
    length_slider.on_changed(on_setting)
    render_button.on_clicked(on_render)
    play_button.on_clicked(on_play)
    chord_box.on_submit(on_chords)
    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('motion_notify_event', on_drag)
    fig.canvas.mpl_connect('button_release_event', on_release)
    for name in ('button_press_event', 'motion_notify_event', 'button_release_event'):
        fig.canvas.mpl_connect(name, on_grab)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('close_event', on_close)
    fig.progression = pitch_mode, length_slider, render_button, play_button, chord_box, timer

    checkbox.on_clicked(update_view)
    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('draw_event', on_draw)
    fig.canvas.mpl_connect('motion_notify_event', on_hover)
    for slider in sliders:
        slider.on_changed(on_slide)
    fig.checkbox, fig.sliders = checkbox, sliders # widgets stop responding once garbage collected

    move_crosshair()
    discard_render()
    draw_view(current)
    chord_box.set_val(progression)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Graph of chord types by dissonance and distance.')
    parser.add_argument(
        'max_pitch', nargs='?', type=float, default=MAX_PITCH,
        help='highest allowed pitch in semitones, e.g. 11 (no octave) or 24 (two octaves); default %(default)s',
    )
    parser.add_argument(
        '-n', '--notes', type=int, default=N_NOTES, choices=range(3, 7),
        help='number of notes in a chord, 3 to 6; default %(default)s',
    )
    parser.add_argument(
        '-p', '--progression', default='', help='chords to start with, e.g. "C, Dm, G7, C"',
    )
    args = parser.parse_args()
    if not 0 < args.max_pitch <= 48:
        parser.error('max_pitch must be above 0 and at most 48')
    graph_chord_regions(args.max_pitch, args.notes, args.progression)
    plt.show()
