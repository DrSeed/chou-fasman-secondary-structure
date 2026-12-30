"""Chou-Fasman secondary structure prediction, and an honest scoreboard.

The method is from 1974: give every amino acid a helix propensity and a sheet
propensity, look for runs where the propensities are high, extend them until
they are not. It is still the clearest worked example of a propensity-based
predictor, and measuring it properly explains why the field moved to profiles
and then to deep networks.
"""
import numpy as np

# Helix and sheet propensities as conventionally tabulated for the
# Chou-Fasman method. Above 1.0 means "found in this state more often than
# chance"; the scale is a ratio, not a probability.
PA = {"E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.16, "F": 1.13,
      "Q": 1.11, "W": 1.08, "I": 1.08, "V": 1.06, "D": 1.01, "H": 1.00,
      "R": 0.98, "T": 0.83, "S": 0.77, "C": 0.70, "Y": 0.69, "N": 0.67,
      "P": 0.57, "G": 0.57}
PB = {"V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37, "L": 1.30,
      "C": 1.19, "T": 1.19, "Q": 1.10, "M": 1.05, "R": 0.93, "N": 0.89,
      "H": 0.87, "A": 0.83, "S": 0.75, "G": 0.75, "K": 0.74, "P": 0.55,
      "D": 0.54, "E": 0.37}
AMINO_ACIDS = sorted(PA)
STATES = ["H", "E", "C"]


# The 3-state Markov chain the demo simulates from. Helix segments average
# about 10 residues, strands about 6, which is roughly what real proteins show.
TRANSITIONS = np.array([[0.90, 0.02, 0.08],     # H -> H, E, C
                        [0.02, 0.82, 0.16],     # E -> ...
                        [0.06, 0.07, 0.87]])    # C -> ...


def emission_matrix(signal=2.0):
    """P(residue | state), proportional to propensity ** signal. `signal`
    controls how much information the sequence really carries."""
    emit = np.array([
        [PA[a] ** signal for a in AMINO_ACIDS],
        [PB[a] ** signal for a in AMINO_ACIDS],
        [1.0 for _ in AMINO_ACIDS],
    ])
    return emit / emit.sum(axis=1, keepdims=True)


def simulate_proteins(rng, n_proteins, length=150, signal=2.0):
    """Generate (sequence, true structure) pairs from the chain above.

    Residues are emitted using the same propensities Chou-Fasman reads, so the
    information the method looks for is genuinely present. This is a best case
    for it, not a fair fight.
    """
    emit = emission_matrix(signal)
    out = []
    for _ in range(n_proteins):
        state = 2
        states, seq = [], []
        for _ in range(length):
            states.append(state)
            seq.append(AMINO_ACIDS[rng.choice(len(AMINO_ACIDS), p=emit[state])])
            state = rng.choice(3, p=TRANSITIONS[state])
        out.append(("".join(seq), "".join(STATES[s] for s in states)))
    return out


def hmm_posterior_decode(seq, signal=2.0):
    """Forward-backward with the TRUE generating parameters, then take the most
    probable state at each position.

    Nothing that only sees the sequence can beat this on average, so it is the
    ceiling every other method in the demo is measured against.
    """
    emit = emission_matrix(signal)
    idx = np.array([AMINO_ACIDS.index(a) for a in seq])
    n, k = len(seq), 3
    alpha = np.zeros((n, k))
    scale = np.zeros(n)
    alpha[0] = np.array([0.0, 0.0, 1.0]) * emit[:, idx[0]]
    scale[0] = alpha[0].sum()
    alpha[0] /= scale[0]
    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ TRANSITIONS) * emit[:, idx[t]]
        scale[t] = alpha[t].sum()
        alpha[t] /= scale[t]
    beta = np.zeros((n, k))
    beta[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta[t] = TRANSITIONS @ (emit[:, idx[t + 1]] * beta[t + 1])
        beta[t] /= scale[t + 1]
    post = alpha * beta
    post /= post.sum(axis=1, keepdims=True)
    return "".join(STATES[i] for i in post.argmax(axis=1))


def window_features(seq, half=6):
    """One-hot encoding of a sliding window, for a learned predictor."""
    padded = "X" * half + seq + "X" * half
    table = {a: i for i, a in enumerate(AMINO_ACIDS)}
    width = 2 * half + 1
    X = np.zeros((len(seq), width * len(AMINO_ACIDS)), dtype=np.float32)
    for i in range(len(seq)):
        for j, a in enumerate(padded[i:i + width]):
            if a in table:
                X[i, j * len(AMINO_ACIDS) + table[a]] = 1.0
    return X


def _scores(seq, table):
    return np.array([table[a] for a in seq])


def chou_fasman(seq, helix_window=6, helix_min=4, sheet_window=5, sheet_min=3,
                helix_seed_mean=1.03, sheet_seed_mean=1.05):
    """Nucleate, extend, resolve conflicts — the original three steps.

    Nucleation: a window of 6 with at least 4 helix-formers starts a helix;
    a window of 5 with at least 3 sheet-formers starts a strand.
    Extension: grow in both directions while the mean propensity of the last
    four residues stays above 1.0.
    Conflict: where both claim a region, the higher mean propensity wins.
    """
    pa, pb = _scores(seq, PA), _scores(seq, PB)
    helix = _nucleate_extend(pa, helix_window, helix_min, seed_mean=helix_seed_mean)
    sheet = _nucleate_extend(pb, sheet_window, sheet_min, seed_mean=sheet_seed_mean)

    pred = np.array(["C"] * len(seq))
    both = helix & sheet
    pred[helix & ~both] = "H"
    pred[sheet & ~both] = "E"
    for start, stop in _runs(both):
        pred[start:stop] = "H" if pa[start:stop].mean() >= pb[start:stop].mean() else "E"
    return "".join(pred)


def _nucleate_extend(score, window, minimum, tail=4, seed_mean=1.0):
    """Nucleate where enough formers cluster AND the window's mean propensity
    clears `seed_mean`. The mean test is not in the 1974 paper; without it,
    roughly half of all residues are helix formers by definition and almost
    every window nucleates."""
    n = len(score)
    seeds = np.zeros(n, dtype=bool)
    formers = score > 1.0
    for i in range(n - window + 1):
        chunk = score[i:i + window]
        if formers[i:i + window].sum() >= minimum and chunk.mean() > seed_mean:
            seeds[i:i + window] = True
    region = seeds.copy()
    for start, stop in _runs(seeds):
        left = start
        while left - 1 >= 0 and score[max(left - 1, 0):left - 1 + tail].mean() > 1.0:
            left -= 1
            region[left] = True
        right = stop
        while right < n and score[max(right - tail + 1, 0):right + 1].mean() > 1.0:
            region[right] = True
            right += 1
    return region


def _runs(mask):
    """Start/stop indices of each True run, in order."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def per_residue_argmax(seq):
    """The simplest possible propensity predictor: whichever propensity is
    highest at that residue, with no runs and no extension."""
    pa, pb = _scores(seq, PA), _scores(seq, PB)
    out = np.where((pa >= pb) & (pa > 1.0), "H",
                   np.where(pb > 1.0, "E", "C"))
    return "".join(out)


def always_coil(seq):
    """The baseline nobody reports: predict the commonest state every time."""
    return "C" * len(seq)


def q3(true, pred):
    t = np.frombuffer(true.encode(), dtype=np.uint8)
    p = np.frombuffer(pred.encode(), dtype=np.uint8)
    return float((t == p).mean())


def confusion(true, pred):
    """3x3 counts, rows = truth, columns = prediction, states in STATES order."""
    t = np.array(list(true))
    p = np.array(list(pred))
    return np.array([[int(((t == a) & (p == b)).sum()) for b in STATES]
                     for a in STATES])
