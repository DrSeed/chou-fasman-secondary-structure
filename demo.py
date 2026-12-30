"""Score Chou-Fasman against a trivial baseline, a trained model and the
information-theoretic ceiling. Writes figures/demo.png and
results/summary.csv."""
import os
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from chou_fasman import (PA, PB, AMINO_ACIDS, STATES, simulate_proteins,
                         chou_fasman, per_residue_argmax, always_coil,
                         hmm_posterior_decode, window_features, q3, confusion)

SEED = 13
N_TRAIN, N_TEST = 150, 100
HELIX_GRID = [1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35]
SHEET_GRID = [1.00, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60]


def mean_q3(data, predict):
    return float(np.mean([q3(truth, predict(seq)) for seq, truth in data]))


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(SEED)

    train = simulate_proteins(rng, N_TRAIN)
    test = simulate_proteins(rng, N_TEST)

    # Tune the nucleation thresholds on the TRAINING set only.
    best, best_score = (1.0, 1.0), -1.0
    for h, s in itertools.product(HELIX_GRID, SHEET_GRID):
        score = mean_q3(train, lambda q, h=h, s=s: chou_fasman(
            q, helix_seed_mean=h, sheet_seed_mean=s))
        if score > best_score:
            best, best_score = (h, s), score

    # A learned predictor over a 13-residue window.
    Xtr = np.vstack([window_features(seq) for seq, _ in train])
    ytr = np.concatenate([np.array(list(truth)) for _, truth in train])
    model = LogisticRegression(max_iter=400, C=0.5, random_state=0)
    model.fit(Xtr, ytr)

    def learned(seq):
        return "".join(model.predict(window_features(seq)))

    methods = {
        "always coil": always_coil,
        "per-residue argmax": per_residue_argmax,
        "Chou-Fasman (textbook)": chou_fasman,
        f"Chou-Fasman (tuned {best[0]}/{best[1]})":
            lambda q: chou_fasman(q, helix_seed_mean=best[0], sheet_seed_mean=best[1]),
        "logistic regression (13-mer)": learned,
        "HMM with true parameters": hmm_posterior_decode,
    }

    rows = []
    for name, fn in methods.items():
        preds = [fn(seq) for seq, _ in test]
        truths = [truth for _, truth in test]
        cm = sum(confusion(t, p) for t, p in zip(truths, preds))
        recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
        rows.append(dict(method=name,
                         q3_test=float(np.mean([q3(t, p) for t, p in zip(truths, preds)])),
                         q3_train=mean_q3(train, fn),
                         recall_H=recall[0], recall_E=recall[1], recall_C=recall[2],
                         predicted_H=float(cm[:, 0].sum() / cm.sum()),
                         predicted_E=float(cm[:, 1].sum() / cm.sum())))
    df = pd.DataFrame(rows).sort_values("q3_test")
    df.to_csv("results/summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    for a in AMINO_ACIDS:
        ax.scatter(PA[a], PB[a], s=14, color="#4C72B0")
        ax.annotate(a, (PA[a], PB[a]), fontsize=8,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(1.0, color="grey", lw=1, ls=":")
    ax.axvline(1.0, color="grey", lw=1, ls=":")
    ax.set_xlabel("Helix propensity $P_\\alpha$")
    ax.set_ylabel("Sheet propensity $P_\\beta$")
    ax.set_title("The entire input signal")
    ax.grid(alpha=0.3)

    ax = axes[1]
    colours = ["#BBBBBB" if "coil" in m else
               "#55A868" if "HMM" in m else "#4C72B0" for m in df.method]
    ax.barh(range(len(df)), df.q3_test * 100, color=colours)
    ax.set_yticks(range(len(df)), df.method, fontsize=8)
    ax.axvline(df.loc[df.method == "always coil", "q3_test"].iloc[0] * 100,
               color="#C44E52", ls="--", lw=1)
    ax.set_xlabel("Q3 on held-out proteins (%)")
    ax.set_title("Red line = predict coil every time")
    for i, v in enumerate(df.q3_test * 100):
        ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=8)
    ax.set_xlim(0, 80)
    ax.grid(alpha=0.3, axis="x")

    ax = axes[2]
    seq, truth = test[0]
    show = ["Chou-Fasman (textbook)", "logistic regression (13-mer)",
            "HMM with true parameters"]
    tracks = [("true", truth)] + [(n, methods[n](seq)) for n in show]
    colour_of = {"H": "#C44E52", "E": "#4C72B0", "C": "#DDDDDD"}
    for row, (name, track) in enumerate(tracks):
        for i, state in enumerate(track[:120]):
            ax.add_patch(plt.Rectangle((i, -row), 1, 0.8,
                                       color=colour_of[state], lw=0))
    ax.set_xlim(0, 120)
    ax.set_ylim(-len(tracks) + 0.1, 1)
    ax.set_yticks([-r + 0.4 for r in range(len(tracks))],
                  [n for n, _ in tracks], fontsize=8)
    ax.set_xlabel("Residue")
    ax.set_title("One test protein (red = helix, blue = sheet)")

    fig.suptitle("Chou-Fasman: a worked example, not a predictor", fontsize=13)
    fig.tight_layout()
    fig.savefig("figures/demo.png", dpi=130)

    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nbest training thresholds: helix {best[0]}, sheet {best[1]} "
          f"(train Q3 {best_score:.3f})")


if __name__ == "__main__":
    main()
