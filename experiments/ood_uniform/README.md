# OOD-Uniform prototype

Implements the shared diagnostic → decision bus from
[`docs/manuscripts/OOD_Uniform_Notes.pdf`](../../docs/manuscripts/OOD_Uniform_Notes.pdf)
with theoretical companion
[`docs/manuscripts/ood_uniform_theory_support.tex`](../../docs/manuscripts/ood_uniform_theory_support.tex).

```bash
PYTHONPATH=. python -m experiments.ood_uniform.run_demo
# → results/ood_uniform_demo.md
```

| Module | Role |
|---|---|
| `pseudo_outcome.py` | ψ, R_PO, ΔR_PO audit identity |
| `scores.py` | s(x), shares h, PAI π with uniform floor, exponential tilt |
| `controller.py` | Eq.(1) action scores + λ EMA intensity |
| `subscribers.py` | SFT tilt, DoE weights, bandit tax, PAI select + Hájek |
| `run_demo.py` | PO audit · PAI MAE · tilt identity · controller path |

**Hard rules from the notes**

1. Diagnostic validity ≠ decision value.
2. Explore / PAI probabilities need a **uniform floor** for IPW.
3. Do not transfer numeric λ across subscriber unit systems.
4. Shuffled-PO / raw-gap ablations stay in the matched-budget horse race.
