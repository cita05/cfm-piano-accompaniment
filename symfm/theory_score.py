"""Theory-grounded differentiable guidance for piano-roll flow matching.

Every term is evaluated on the *soft* occupancy ``a = sigmoid(SLOPE * (x - .5))``
so gradients reach the continuous roll ``x``.  Hard note events (threshold at
0.5) are piecewise constant and carry no useful gradient.

What replaced the old reg/sus/chord heuristics
----------------------------------------------
The previous score (``1 - 2*reg + sus + 0.5*chord``) was a collection of
engineering constraints, not music theory:

* ``reg`` pushed all accompaniment below the melody's mean pitch.  On 88 keys
  the low-register "escape route" is gone, so this term fights the data prior
  instead of shaping music.  Removed.
* ``chord`` rewarded every active cell being a chord tone, which systematically
  deletes passing tones, suspensions and colour tones.  It optimises chord
  hit-rate, not musical quality.  Removed.
* ``sus`` rewarded any temporal overlap regardless of *how* voices move.
  Replaced by an explicit voice-leading term below.

The new terms and their primary sources
---------------------------------------
voice_leading  Huron, "Tone and Voice: A Derivation of the Rules of
               Voice-Leading from Perceptual Principles", Music Perception
               19(1), 2001, 1-64; Tymoczko, "A Geometry of Music", OUP 2011.
               Principle: prefer conjunct (stepwise) motion, retain common
               tones, avoid large leaps.  Implemented as a smooth 1-D
               earth-mover-style penalty on pitch displacement between
               adjacent time frames, computed on soft occupancy.  A summed
               (additive over voices) displacement cost satisfies Tymoczko's
               admissibility requirement; a max-cost does not.

metrical       Krebs, "Fantasy Pieces: Metrical Dissonance in the Music of
               Robert Schumann", OUP 1999, ch.2; the cognitive model
               "Towards a cognitively based quantification of metrical
               dissonance" (in Oxford Graphic Music Analysis handbook): the
               weight of a metrical position equals the number of pulse
               levels coinciding there.  Metre grid derived from
               ``steps_per_bar`` with levels 1/2/4/8/16.  This is a *soft*
               accent, not a hard rule -- off-beat onsets are allowed and are
               the basis of expressive displacement dissonance (Krebs).

arousal        Berlyne's collative-arousal (Wundt-curve) inverted U; supported
               for musical preference by Chmiel & Schubert, "Back to the
               inverted-U for music preference: A review of the literature",
               Psychology of Music 45(6), 2017; Gold et al., J. Neuroscience
               2019.  Encoded as a *bimodal* penalty on a differentiable
               complexity estimate (note density), pulling toward a moderate
               target instead of maximising or minimising.  OFF by default:
               the optimum is listener/culture-dependent, and this term is the
               least numerically standardised of the three.

Note on differentiation
-----------------------
Piano rolls are thresholded masks, so any objective on hard note events is
piecewise constant with zero gradient a.e.  We follow the standard workaround
(FGG, Zhu et al. 2024, arXiv:2410.08435) of evaluating on continuous
occupancies.  The guidance itself (flow.sample) uses a *normalised* gradient,
so term magnitudes chiefly affect direction via their local Jacobians, not
their absolute scale; weights below are therefore directional knobs, not
loss balances.

Literature caveat: these theories are rooted in Western common-practice /
tonal pop.  POP909 is pop piano, so applicability is empirical, not given.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

SLOPE = 6.0


@dataclass(frozen=True)
class TheoryWeights:
    voice_leading: float = 1.0
    metrical: float = 0.3
    arousal: float = 0.0


WEIGHTS = TheoryWeights()


def _metre_grid(steps_per_bar: int, device: str | torch.device) -> Tensor:
    """Pulse-level coincidence count per step within a bar (Krebs / cognitive model).

    For 16 steps: level-1 pulses at every step, level-2 at every 2nd, level-4
    at every 4th, etc.  The count at a step is the number of levels that land
    on it; normalised to [0, 1] by its max.  Onsets at strong positions are
    metrically consonant; the profile is soft so off-beat onsets survive.
    """
    steps = torch.arange(steps_per_bar, device=device)
    weights = torch.zeros(steps_per_bar, device=device, dtype=torch.float32)
    level = 1
    while level <= steps_per_bar:
        weights += (steps % level == 0).float()
        level *= 2
    return (weights / weights.max().clamp_min(1.0)).unsqueeze(0)  # (1, S)


def _voice_leading(a: Tensor) -> Tensor:
    """Conjunct-motion reward from soft pitch displacement between frames.

    ``a`` is ``(B, P, S)`` soft occupancy.  At each adjacent frame pair we
    compute a soft earth-mover-style distance: the L1 distance between the
    normalised pitch histograms of frame t and t+1 (their cumulative sums).
    This penalises moving note mass far along the pitch axis, i.e. rewards
    stepwise voice motion and common-tone retention, while being additive
    across the distribution (satisfying Tymoczko's crossing-admissibility).

    Returns a single scalar for the batch (differentiable).
    """
    mass = a.sum(dim=1).clamp_min(1e-6)            # (B, S)
    p = a / mass.unsqueeze(1)                      # (B, P, S) normalised over pitch
    cdf = p.cumsum(dim=1)                          # (B, P, S)
    # 1-D Wasserstein-1 between adjacent frame histograms = sum |CDF_t - CDF_{t+1}|
    w1 = (cdf[:, :, :-1] - cdf[:, :, 1:]).abs().sum(dim=1).mean(dim=1)  # (B,)
    return -w1                                     # reward = -displacement


def _metrical(a: Tensor, metre: Tensor) -> Tensor:
    """Soft metrical-accent reward: align onset salience with metre weights.

    Onset salience at step t is the positive rise in occupancy from t-1 to t,
    summed over pitch.  Reward its correlation with the metre profile so that
    strong pulses carry more attacks.  Off-beat onsets are not forbidden,
    only less rewarded -- preserving displacement dissonance as expression.
    """
    prev = torch.cat((torch.zeros_like(a[:, :, :1]), a[:, :, :-1]), dim=-1)
    onset = (a - prev).clamp_min(0).sum(dim=1)     # (B, S)
    return (onset * metre).sum(dim=1) / onset.sum(dim=1).clamp_min(1e-6)


def _arousal(a: Tensor, target: float, sigma: float = 0.02) -> Tensor:
    """Inverted-U (bimodal) penalty on note density, pulled toward ``target``."""
    density = a.mean(dim=(1, 2))                   # (B,)
    return -((density - target) / sigma) ** 2


def make_score_fn(
    device: str | torch.device,
    *,
    weights: TheoryWeights = WEIGHTS,
    steps_per_bar: int = 16,
    density_target: float = 0.04,
    voice_leading: bool = True,
    metrical: bool = True,
    arousal: bool = False,
):
    """Return ``f(x) -> (B,)`` scoring ``(B, 1, P, S)`` rolls with theory priors.

    The theory terms depend only on the roll ``x`` and the metre grid.  Chord
    conditioning remains in the model itself (it is a model input), not in
    the guidance objective.
    """
    metre_bar = _metre_grid(steps_per_bar, device)  # (1, steps_per_bar)

    def score(x: Tensor) -> Tensor:
        a = torch.sigmoid(SLOPE * (x[:, 0] - 0.5))  # (B, P, S)
        s = a.shape[-1]
        # Metre is periodic per bar; tile to cover 4/8-bar windows alike.
        metre = metre_bar.repeat(1, (s + steps_per_bar - 1) // steps_per_bar)[..., :s]
        total = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        if voice_leading:
            total = total + weights.voice_leading * _voice_leading(a)
        if metrical:
            total = total + weights.metrical * _metrical(a, metre)
        if arousal:
            total = total + weights.arousal * _arousal(a, density_target)
        return total

    return score
