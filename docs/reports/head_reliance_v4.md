# Head-Reliance Test — v4

Blanks the entire box (occlusion_fraction=1.0 -- a head box has no body left over to test a shortcut against, so the whole box is blanked; see configs/evaluation.yaml) of every correctly-detected ground-truth box and re-predicts. A class that survives with zero legitimate class-bearing evidence in the box means the model classified off something else -- surrounding context for a head-only box, torso/clothing/pose for a person box -- the shortcut `helmet-dataset-v3` exists to remove. See `.claude/feature-specs/head-level-reannotation.md`.

Images evaluated: 163
Correctly-detected boxes tested: 292

## Outcomes

| Outcome | Count | Fraction |
|---|---|---|
| unchanged | 0 | 0.0000 |
| flipped | 0 | 0.0000 |
| disappeared | 292 | 1.0000 |

## Gate

class-unchanged fraction **0.0000** <= target (0.1) -- ✅ PASSED.

Baseline (v2, person-level, measured ad hoc against Round 1): 47.5% class-unchanged.

The re-annotation fixed the shortcut this test exists to catch.
