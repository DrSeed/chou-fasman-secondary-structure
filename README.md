# Chou-Fasman Secondary Structure Prediction

> The textbook version of Chou-Fasman scores 39.8% here. Predicting "coil" for every residue scores 47.8%.

## Demo Output

![Demo](figures/demo.png)

Produced from simulated proteins by `demo.py`: the propensity table that is the method's entire input, Q3 on held-out proteins for six predictors, and one test protein shown as tracks.

## Why This Exists

Chou-Fasman is in every bioinformatics course, usually without a number attached. Putting a number on it needs three things most write-ups skip: a trivial baseline, a held-out test set, and a ceiling. Here the data are simulated from a 3-state Markov chain whose emissions *are* the Chou-Fasman propensities, so the signal the method looks for is genuinely present and the true generating model is available as the ceiling. There is nowhere for the method to hide.

## How It Works

| Function | What it does |
|----------|--------------|
| `simulate_proteins` | 3-state chain (helix/sheet/coil); residues emitted in proportion to propensity^signal |
| `chou_fasman` | Nucleate, extend, resolve conflicts — the original three steps |
| `per_residue_argmax` | The crudest propensity predictor: no runs, no extension |
| `always_coil` | The baseline nobody reports |
| `hmm_posterior_decode` | Forward-backward with the *true* parameters; nothing that sees only the sequence can beat it |
| `window_features` | One-hot 13-residue windows for a learned predictor |

One deviation from 1974 is marked in the code: nucleation also requires the window's mean propensity to clear a threshold. Without it, roughly half of all residues count as helix formers, so nearly every window nucleates and the method predicts structure everywhere.

## Results

150 training proteins, 100 held-out test proteins, 150 residues each (47.8% coil, 32% helix, 20% sheet):

| Method | Q3 (test) | Q3 (train) | helix recall | sheet recall | coil recall |
|--------|-----------|------------|--------------|--------------|-------------|
| Chou-Fasman (textbook thresholds) | 39.8% | 38.0% | 0.57 | 0.88 | 0.09 |
| per-residue argmax                | 42.9% | 42.6% | 0.47 | 0.67 | 0.30 |
| **always coil**                   | **47.8%** | 49.5% | 0.00 | 0.00 | 1.00 |
| Chou-Fasman (thresholds tuned on train) | 57.7% | 55.7% | 0.52 | 0.14 | 0.80 |
| logistic regression, 13-mer window | 62.3% | 63.1% | 0.58 | 0.41 | 0.74 |
| HMM with the true parameters (ceiling) | 64.0% | 63.0% | 0.63 | 0.42 | 0.74 |

Four things worth taking from that table.

**The textbook thresholds lose to the baseline.** Not because the idea is wrong, but because nucleating at propensity > 1.0 makes 95% of residues part of some predicted element. Its sheet recall is 0.88 — it finds nearly every strand, by calling 60% of all residues a strand.

**Tuning the two thresholds on training data recovers 18 points.** 39.8% to 57.7%, and the gain holds up on data the tuning never saw (train 55.7%, test 57.7%). The structure of the method was never the problem.

**The ceiling is 64%.** With the exact generating model — the true transition matrix, the true emissions, optimal posterior decoding — the task is 64% solvable from sequence alone. A learned 13-mer logistic regression gets 62.3%, within two points of that. So the headroom above the trained model is nearly nothing, and the headroom above *the baseline* is only 16 points to begin with.

**Everything good at Q3 is bad at sheets.** The tuned version trades sheet recall from 0.88 to 0.14 for 18 points of Q3. Q3 rewards predicting the common class. Any single-number accuracy on an imbalanced problem does.

## When NOT to Use This

- **Actual secondary-structure prediction.** Use PSIPRED, SPIDER, NetSurfP, or read it off an AlphaFold model. Modern methods reach 80-85% Q3 on real proteins, because they use evolutionary profiles — information no single sequence contains.
- **Real proteins.** These numbers are from simulated sequences generated from the propensity model itself, which flatters any propensity method. Real Q3 for Chou-Fasman is around 50%, in the same place relative to its baseline.
- **Comparing published Q3 values.** Q3 depends on the class balance of the test set, and that varies between benchmarks. Report per-class recall too, as above.
- **Local structure questions.** Identical pentapeptides appear in helices in one protein and strands in another; no window-based method can resolve that in principle.

## The Uncomfortable Truth

Every method in that table except one is beaten, or nearly beaten, by a constant. Q3 is reported in papers as if 60% meant "right about three times in five"; here it mostly means "correctly notices that coil is common". The baseline and the ceiling cost ten lines each and change how every other number reads — which is exactly why they are so rarely included.

## Further Reading

- Chou P. Y. & Fasman G. D. "Prediction of protein conformation." Biochemistry (1974).
- Chou P. Y. & Fasman G. D. "Empirical predictions of protein conformation." Annual Review of Biochemistry (1978).
- Kabsch W. & Sander C. "How good are predictions of protein secondary structure?" FEBS Letters (1983).
- Rost B. & Sander C. "Prediction of protein secondary structure at better than 70% accuracy." Journal of Molecular Biology (1993).
- Jumper J. et al. "Highly accurate protein structure prediction with AlphaFold." Nature (2021).
