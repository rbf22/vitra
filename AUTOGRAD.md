# Reviewing structure optimization

Run `python -m pytest -q` from the checkout. The CPU checks in
`tests/test_autograd.py` use the bundled alanine structure, a synthetic
Gly–Ser peptide, and a density with known behavior at the angular boundary.

The registered scoring modules load 12 tensors from the bundled checkpoint.
Inspect `ForceField().unsupported_weights` for the four electrostatic weights
without corresponding implementations. Loading a tensor does not prove
that its term is active. Electrostatics and rotamer violation still need
implementation work. The score is experimental.

Peptide constraints now use degrees and match complete CA–C–N–CA groups
within a batch, chain and alternative. Consecutive residue numbers are
still a proxy for connectivity. The first nitrogen of a chain is terminal.
Missing angles contribute zero to their respective density terms.

The torsion models take real-valued inputs. A tiny displacement across
±π in the planar alanine example previously changed the score discontinuously.
Within 0.1 radians of each seam, the implementation blends log scores from
adjacent images using a cubic smoothstep, with equal weights at the seam.
Multiple seams use products of the weights. This is an experimental scoring
choice, not a retrained or normalized periodic density. It evaluates images
slightly beyond the training interval. Validate the width and energetics
on independent structures before scientific use.

Both optimizer import paths return detached scores and coordinates for
the lowest summed score evaluated across the batch, including the last
Adam update. Unmapped input atoms keep their original positions. They
do not follow their bonded neighbors and may need rebuilding before export.

The changed scoring function required regenerating `tests/reference_data.pt`
with `PYTHONPATH=. python scripts/generate_reference_data.py`. This file
checks repeatability. Independent geometry and gradient tests check the
underlying calculations.
