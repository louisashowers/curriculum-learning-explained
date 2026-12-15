# Figures

| File | What it shows |
| --- | --- |
| `pipeline.png` | The paper's experiment: score → sort → LoRA fine-tune → evaluate |
| `metric_disagreement.png` | Entropy vs. logit gap on two token distributions, and the VACC curve |
| `orderings.png` | The same examples under each curriculum strategy |
| `results_heatmap.png` | The paper's Tables 1–5 as gains over baseline, with noise faded |

Regenerate them all with `python make_figures.py` (needs numpy and matplotlib).
