"""
Difficulty metrics and curriculum builders from
"What Makes a Good Curriculum? Disentangling the Effects of Data Ordering
on LLM Mathematical Reasoning" (Jia et al., ACL 2026).

The big idea
------------
Curriculum learning = reorder the SAME training examples by "difficulty"
before fine-tuning. The paper asks: what should "difficulty" mean? It tests
five families of metrics. This file implements every model-side and
task-side metric from Section 2.1 of the paper, plus the curriculum
orderings from Section 2.2, so you can see exactly how each one is computed.

How the model-side metrics connect to the transformer
-----------------------------------------------------
At every generated position t, the LM head outputs logits over the whole
vocabulary. Softmax turns them into probabilities. The paper looks at:
  * l_t        = log-probability of the token the model actually emitted
  * top-k list = the k most likely candidate tokens (k = 5 in the paper)
Every model-side metric below is a different summary of those numbers.

The paper samples each problem 20 times at temperature 0.7 and averages
each metric over the 20 completions (see `average_over_samples`).

Only numpy is needed for the metrics and the demo. `topk_logprobs_from_model`
shows how to get the inputs from a real Hugging Face model and needs
`torch` + `transformers`.

Run the demo:   python metrics.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Data structure: what we record for ONE generated completion
# ---------------------------------------------------------------------------

@dataclass
class Completion:
    """Everything the model-side metrics need for one generated answer.

    emitted_logprobs : shape (T,)
        l_t = log p(y_t | y_<t, x), the log-prob of the token actually chosen
        at each of the T generated positions.
    topk_logprobs : shape (T, k)
        log-probs of the k most likely candidate tokens at each position,
        sorted from most to least likely (so column 0 is the top choice).
    correct : bool
        Whether the final answer was right (used by Acc@K and VACC).
    """
    emitted_logprobs: np.ndarray
    topk_logprobs: np.ndarray
    correct: bool


def truncated_distribution(topk_logprobs: np.ndarray) -> np.ndarray:
    """q_{t,i}: renormalize the top-k candidates so they sum to 1 at each position.

    q_{t,i} = exp(l_{t,i}) / sum_j exp(l_{t,j})      (paper, Sec. 2.1.2)

    This is just softmax applied to the top-k log-probs. Subtracting the row
    max first keeps the exponentials numerically stable.
    """
    shifted = topk_logprobs - topk_logprobs.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def _entropy_per_position(topk_logprobs: np.ndarray, log_base: float) -> np.ndarray:
    """Entropy of the truncated distribution at each position: -sum_i q log q."""
    q = truncated_distribution(topk_logprobs)
    q = np.clip(q, 1e-12, 1.0)                     # avoid log(0)
    return -(q * np.log(q)).sum(axis=1) / np.log(log_base)


# ---------------------------------------------------------------------------
# Model Surprisal: how unexpected is the text to the model? (perplexity)
# ---------------------------------------------------------------------------

def sequence_level_perplexity(c: Completion) -> float:
    """SLP = exp( -(1/T) * sum_t l_t )                         (Eq. 2)

    Average log-prob of the emitted tokens, turned back into a perplexity.
    Low SLP = the model found its own answer very predictable ("easy").
    """
    return float(np.exp(-np.mean(c.emitted_logprobs)))


def token_level_perplexity(c: Completion) -> float:
    """TLP = exp( (1/T) * sum_t [ -sum_i q_{t,i} log q_{t,i} ] )   (Eq. 3)

    Despite the name, this is an entropy-based measure: the exponential of
    the average natural-log entropy of the top-k distribution. High TLP =
    the model was spread across several candidates at many positions.
    """
    return float(np.exp(np.mean(_entropy_per_position(c.topk_logprobs, np.e))))


# ---------------------------------------------------------------------------
# Confidence Margin: how decisively does the model prefer its top choice?
# ---------------------------------------------------------------------------

def logit_gap(c: Completion) -> float:
    """LG = (1/U) * sum_{t in G} ( l_{t,(1)} - l_{t,(2)} )      (Eq. 4)

    Gap between the best and second-best candidate's log-prob, averaged over
    positions that have at least two candidates (G). A big gap means the
    model was decisive. NOTE: large LG = HIGH confidence, so "easy" means a
    large gap, which is the opposite direction from perplexity and entropy.
    """
    valid = np.isfinite(c.topk_logprobs[:, 1])    # positions with >= 2 candidates
    if not valid.any():
        return float("nan")
    gaps = c.topk_logprobs[valid, 0] - c.topk_logprobs[valid, 1]
    return float(gaps.mean())


# ---------------------------------------------------------------------------
# Predictive Uncertainty: how spread out are the model's predictions? (entropy)
# ---------------------------------------------------------------------------

def sequence_level_entropy(c: Completion) -> float:
    """SLE = sum_t [ -sum_i q_{t,i} log2 q_{t,i} ]              (Eq. 5)

    Total uncertainty over the whole answer, in bits. Because it is a SUM,
    longer answers tend to get larger SLE.
    """
    return float(_entropy_per_position(c.topk_logprobs, 2).sum())


def token_level_entropy(c: Completion) -> float:
    """TLE = -sum_i q_{t,i} log2 q_{t,i}, averaged over positions   (Eq. 6)

    The paper defines TLE per token; to get one number per problem we take the
    mean over positions (our assumption). Unlike SLE, it does not grow with
    answer length.
    """
    return float(_entropy_per_position(c.topk_logprobs, 2).mean())


# ---------------------------------------------------------------------------
# Task-aligned metrics: computed from right/wrong outcomes over K tries
# ---------------------------------------------------------------------------

def acc_at_k(completions: Sequence[Completion]) -> float:
    """ACC = (1/K) * sum_s z_s = p_hat                          (Eq. 1)

    Fraction of the K sampled answers that were correct. High ACC = easy.
    """
    return float(np.mean([c.correct for c in completions]))


def variance_of_acc(completions: Sequence[Completion]) -> float:
    """VACC = p_hat * (1 - p_hat)                               (Eq. 7)

    Decision variability. It is 0 when the model is always right or always
    wrong, and peaks at 0.25 when it is right exactly half the time, so high
    VACC marks problems at the edge of what the model can do.
    Note: VACC is a direct function of ACC, so the two are not independent.
    """
    p = acc_at_k(completions)
    return p * (1 - p)


# ---------------------------------------------------------------------------
# Putting it together for one problem
# ---------------------------------------------------------------------------

PER_COMPLETION_METRICS: dict[str, Callable[[Completion], float]] = {
    "SLP": sequence_level_perplexity,
    "TLP": token_level_perplexity,
    "LG": logit_gap,
    "SLE": sequence_level_entropy,
    "TLE": token_level_entropy,
}


def average_over_samples(completions: Sequence[Completion]) -> dict[str, float]:
    """All metrics for ONE problem, averaged over its K completions.

    The paper uses K = 20 completions at temperature 0.7.
    """
    scores = {name: float(np.nanmean([fn(c) for c in completions]))
              for name, fn in PER_COMPLETION_METRICS.items()}
    scores["ACC"] = acc_at_k(completions)
    scores["VACC"] = variance_of_acc(completions)
    return scores


# ---------------------------------------------------------------------------
# Curriculum construction (Section 2.2 and Appendix B)
# ---------------------------------------------------------------------------

def build_curriculum(examples: list, scores: Sequence[float], strategy: str,
                     tier: str | None = None, seed: int = 0) -> list:
    """Reorder training examples by a difficulty score.

    The training data never changes, only its ORDER (or, for single_tier,
    which third of it is used). That is the paper's key design choice: it
    isolates the effect of ordering from everything else.

    strategy:
      "shuffle"        random order (the paper's baseline)
      "forward"        ascending score   (FCL, the paper's up arrow)
      "reverse"        descending score  (RCL, the paper's down arrow)
      "group_forward"  split into Low/Medium/High thirds, shuffle inside each,
                       then train Low -> Medium -> High   (GFC)
      "group_reverse"  same thirds, High -> Medium -> Low  (GRC)
      "single_tier"    train only on one shuffled third: tier = "low",
                       "medium" or "high"                 (SGC)

    Careful with direction: "forward" always means ascending SCORE. Whether
    that is easy -> hard depends on the metric. For ACC and LG a high score
    means easy, so ascending ACC actually goes hard -> easy.
    """
    rng = random.Random(seed)
    order = sorted(range(len(examples)), key=lambda i: scores[i])   # ascending

    if strategy == "shuffle":
        order = list(range(len(examples)))
        rng.shuffle(order)
    elif strategy == "forward":
        pass
    elif strategy == "reverse":
        order = order[::-1]
    elif strategy in ("group_forward", "group_reverse", "single_tier"):
        thirds = [list(t) for t in np.array_split(order, 3)]          # low, medium, high
        for t in thirds:
            rng.shuffle(t)
        if strategy == "group_forward":
            order = thirds[0] + thirds[1] + thirds[2]
        elif strategy == "group_reverse":
            order = thirds[2] + thirds[1] + thirds[0]
        else:
            names = {"low": 0, "medium": 1, "high": 2}
            if tier not in names:
                raise ValueError('single_tier needs tier="low", "medium" or "high"')
            order = thirds[names[tier]]
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    return [examples[i] for i in order]


# ---------------------------------------------------------------------------
# Getting real inputs from a Hugging Face model (optional)
# ---------------------------------------------------------------------------

def topk_logprobs_from_model(model, tokenizer, prompt: str, k: int = 5,
                             temperature: float = 0.7, max_new_tokens: int = 256
                             ) -> tuple[str, np.ndarray, np.ndarray]:
    """Sample one answer and record what the metrics need.

    Returns (answer_text, emitted_logprobs (T,), topk_logprobs (T, k)).
    Requires torch and transformers (output_logits needs transformers >= 4.38).
    Call it K times per problem, check each answer for correctness, and wrap
    the results in Completion objects.
    """
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=True, temperature=temperature,
                             max_new_tokens=max_new_tokens,
                             return_dict_in_generate=True, output_logits=True)

    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = out.sequences[0, prompt_len:]
    # One logits tensor per generated step -> log-softmax over the vocabulary.
    logprobs = torch.stack([torch.log_softmax(l[0].float(), dim=-1) for l in out.logits])
    emitted = logprobs.gather(1, new_tokens.unsqueeze(1)).squeeze(1)
    topk = logprobs.topk(k, dim=-1).values                       # already sorted

    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text, emitted.cpu().numpy(), topk.cpu().numpy()


# ---------------------------------------------------------------------------
# Demo with hand-made numbers (no model needed)
# ---------------------------------------------------------------------------

def _fake_completion(rng: np.random.Generator, confidence: float, length: int,
                     correct: bool, k: int = 5) -> Completion:
    """Make a plausible completion. Higher `confidence` = a sharper top choice."""
    logits = rng.normal(0, 1, size=(length, k))
    logits[:, 0] += confidence                     # boost the top candidate
    logits = -np.sort(-logits, axis=1)             # sort descending
    logprobs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return Completion(emitted_logprobs=logprobs[:, 0],
                      topk_logprobs=logprobs, correct=correct)


def _demo() -> None:
    rng = np.random.default_rng(7)
    problems = {
        # name: (confidence, answer length, fraction of the 20 samples correct)
        "2 + 3 x 4":                    (6.0, 12, 1.00),
        "Train speed word problem":     (3.0, 40, 0.75),
        "Probability with dice":        (1.5, 60, 0.50),
        "Integral with substitution":   (0.5, 90, 0.10),
    }

    names, table = [], []
    for name, (conf, length, frac) in problems.items():
        n_right = round(20 * frac)
        samples = [_fake_completion(rng, conf, length, correct=i < n_right)
                   for i in range(20)]
        names.append(name)
        table.append(average_over_samples(samples))

    cols = ["ACC", "VACC", "SLP", "TLP", "LG", "SLE", "TLE"]
    print(f"{'problem':30s}" + "".join(f"{c:>8s}" for c in cols))
    for name, row in zip(names, table):
        print(f"{name:30s}" + "".join(f"{row[c]:8.2f}" for c in cols))

    print("\nForward curriculum by token-level entropy (low -> high):")
    for p in build_curriculum(names, [r["TLE"] for r in table], "forward"):
        print("  ", p)

    print("\nReverse curriculum by logit gap (high confidence first):")
    for p in build_curriculum(names, [r["LG"] for r in table], "reverse"):
        print("  ", p)

    print("\nNote how VACC is highest for the dice problem (right half the time),")
    print("while ACC and the entropy metrics rank the problems in a simple line.")


if __name__ == "__main__":
    _demo()
