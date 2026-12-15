# Code: difficulty metrics and curriculum builders

[`metrics.py`](metrics.py) implements every difficulty metric from Section 2.1 of the paper and every curriculum ordering from Section 2.2 / Appendix B. Each function's docstring cites the equation number it implements.

## Run the demo
```bash
pip install numpy
python metrics.py
```
The demo scores four made-up math problems (from "2 + 3 x 4" to an integral), prints every metric, and builds two curricula from them. No model or GPU needed.

## What's inside
| Function | Paper | What it measures |
| --- | --- | --- |
| `sequence_level_perplexity` | Eq. 2 (SLP) | How predictable the model found its own answer |
| `token_level_perplexity` | Eq. 3 (TLP) | exp of the average top-k entropy per token |
| `logit_gap` | Eq. 4 (LG) | Gap between the top two candidates: decisiveness |
| `sequence_level_entropy` | Eq. 5 (SLE) | Total uncertainty over the answer, in bits |
| `token_level_entropy` | Eq. 6 (TLE) | Average per-token uncertainty, in bits |
| `acc_at_k` | Eq. 1 (ACC) | Fraction of K samples that were correct |
| `variance_of_acc` | Eq. 7 (VACC) | p(1 − p): peaks for problems solved half the time |
| `average_over_samples` | Sec. 2.1.2 | All metrics for one problem, averaged over K samples |
| `build_curriculum` | Sec. 2.2, App. B | Forward, reverse, grouped, single-tier, or shuffled order |
| `topk_logprobs_from_model` | Sec. 2.1.2 | Gets real inputs from a Hugging Face model (needs `torch`, `transformers`) |

## The core step in pseudocode
```
for each training problem x:
    repeat K = 20 times:
        sample an answer at temperature 0.7
        record, at every generated token: log-prob of the chosen token,
            and the log-probs of the top-5 candidates
        record whether the final answer is correct
    difficulty[x] = metric averaged over the K samples

order = sort problems by difficulty            # ascending = forward, descending = reverse
fine-tune the base model on the problems in that order (everything else fixed)
```
