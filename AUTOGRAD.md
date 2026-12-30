# Reviewing structure optimization

Run `python -m pytest -q` from the checkout. The CPU checks in
`tests/test_autograd.py` use the bundled alanine structure, a synthetic
Gly–Ser peptide, and a density with known behavior at the angular boundary.

The registered modules now load all 16 bundled checkpoint tensors strictly.
The score is experimental. Rotamer violation is still a placeholder.

## Electrostatic model

The historical implementation at `a66596b:vitra/energies/Electro_net.py`
computed four contributions but returned only the nonvirtual term. Only
the global and ordinary electrostatic weights had nonzero checkpoint values.
The default restores screened charge pairs, radius and hydrogen-bond floors,
equal sharing between endpoints and per-atom accessibility scaling. Pairs
are deduplicated before scoring. The upstream neighbor list still limits
the full model to 7 Å even though the standalone module accepts 15 Å.

Enable any subset of the provisional terms explicitly.

```python
model = ForceField(device="cpu", electrostatic_corrections=("kon", "stack", "helix"))
```

| Parameter | Contribution |
|---|---|
| weightNonVirt | Screened nonvirtual charge pairs |
| weightKon | Interchain approach correction for nondipolar charge sites |
| weightargStack | Parallel or antiparallel Arg CZ pairs and Arg CZ with Phe/Tyr RC |
| weightotherVirtuals | Experimental helix end charges inferred from hydrogen bonds |

Each term uses the ordinary multiplier `1 + tanh(weight)`. For the last
three this mapping is inferred. Zero initializes the multiplier to one.
Stacking uses the acute interplane angle for attenuation and CZ for Arg,
correcting inconsistent angle/distance and atom comparisons in the archive.
It requires explicit centers and valid plane partners. Helix inference
requires a single conformer. Hard distance and angle cutoffs are piecewise
differentiable. These terms need calibration before production use.

Run `python -m pytest tests/test_electro.py tests/test_autograd.py` for
pair, gradient, masking, checkpoint and optimizer checks.

## Geometry and optimization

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
