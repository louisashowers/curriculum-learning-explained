# What Makes a Good Curriculum? — Explained

A learning resource for **Jia et al. (ACL 2026), *What Makes a Good Curriculum? Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning***.
DS 6340 · Generative AI Models in Theory and Practice · Vanderbilt University · Fall 2026
By Louisa Showers and Carleigh Steel

> **Watch the presentation:** _video link coming soon_
> **Try the interactive Curriculum Lab:** [https://louisashowers.github.io/curriculum-learning-explained/](https://louisashowers.github.io/curriculum-learning-explained/)

**One-sentence summary:** The order of training data is a real learning signal for LLMs, but there is no universal best order — it depends on the model, the task, and how you measure "difficulty."

## Contents
1. [The problem](#1-the-problem)
2. [What this paper adds](#2-what-this-paper-adds)
3. [How it works](#3-how-it-works)
4. [Results](#4-results)
5. [Our critique](#5-our-critique)
6. [Interactive Curriculum Lab](#6-interactive-curriculum-lab)
7. [Question for you](#7-question-for-you)
8. [References](#8-references)

## 1. The problem
When people learn math, nobody starts with integrals: we learn arithmetic first and build up. **Curriculum learning** applies that idea to machine learning. Keep the training set exactly the same, but sort it from easy to hard before training.

Bengio et al. (2009) named and formalized the idea. They described a curriculum as a sequence of training distributions that starts by weighting easy examples and gradually shifts toward the full dataset. In their experiments (shape recognition and a Wikipedia language model), easy-first training beat both random order and hard-to-easy order. But they were explicit about what they *couldn't* answer: they had no general principle for choosing the ordering, and why curricula help was "still to be clarified."

Fifteen years later, those questions are still open, and curriculum learning is now popular for improving LLM reasoning. Soviany et al.'s (2022) survey of nearly 200 curriculum papers names the two main obstacles: ranking examples by difficulty, and choosing how fast to move through them. The survey also shows the evidence pointing both ways. "Anti-curriculum" (hard → easy) has worked better in some settings, such as noisy speech recognition, and the authors warn that a curriculum "may degrade data diversity and produce worse results." Studies of LLM curricula are hard to compare for three reasons:

- **"Difficulty" means something different in every paper.** NLP work has used sentence length, word rarity, model loss, and uncertainty (Soviany et al., 2022); recent LLM work adds ratings from a large LLM.
- **Training setups differ.** Different models, datasets, and hyperparameters make it impossible to isolate the effect of order.
- **Many use online or RL curricula,** where the order changes during training based on rewards or model feedback. That mixes the effect of data order with optimization and reward effects.

So nobody could say *when* curriculum learning helps, *which direction* is better, or *which difficulty measure* to use.

## 2. What this paper adds
Jia et al. run a **controlled, offline** experiment. In Soviany et al.'s taxonomy, this is "vanilla" curriculum learning: the order is fixed by a rule before training starts, rather than re-ranked from the model's loss as training goes ("self-paced" learning). Everything else is held fixed: the same 20,000 MetaMathQA math problems, the same supervised fine-tuning (LoRA, identical hyperparameters), and three base models (Gemma3-4B, Mistral-7B, Llama3.1-8B). **The only thing that changes between runs is the order of the training data.**

**About the training data.** MetaMathQA (Yu et al., 2023) is a 395K-problem dataset that GPT-3.5-Turbo generated from the GSM8K and MATH *training* sets. It includes extra worked solutions, rephrased questions, and "backward" questions that hide one number and give the final answer. Yu et al. found that this variety in question types, not just volume, drove their accuracy gains. Jia et al. train on a 20K subset of it.

Their contributions:

1. **A taxonomy of difficulty** with five families: problem difficulty, model surprisal, confidence margin, predictive uncertainty, and decision variability (details in [Section 3](#3-how-it-works)).
2. **A direct comparison of orderings:** forward (ascending), reverse (descending), grouped (sorted by thirds, shuffled within each third), and single-tier, all against a randomly shuffled baseline.
3. **Evaluation across difficulty levels:** one in-distribution set (MetaMathQA) and four out-of-distribution benchmarks from easy to hard (ASDiv, GSM8K, MBench, MATH).

Their headline finding: **order alone changes accuracy, but no curriculum wins everywhere.** The best choice depends on the model, the task, and the difficulty metric.

## 3. How it works

![Pipeline: 20K problems are scored, sorted into a curriculum, used for LoRA fine-tuning, and evaluated on five benchmarks](figures/pipeline.png)

### Step 1: Score every training problem
Most of the metrics come straight from the transformer's **LM head**. At each generated position *t*, the model outputs logits over the vocabulary, and softmax turns them into probabilities. The paper records two things at each position: the log-probability of the token the model actually chose, $\ell_t$, and the log-probabilities of the **top 5** candidates, $\ell_{t,1}, \dots, \ell_{t,5}$. Renormalizing those 5 gives a small distribution $q_{t,i}$.

Each problem is sampled **K = 20 times at temperature 0.7**, and every metric is averaged over the 20 samples.

| Family | Metric | Formula | A high score means |
| --- | --- | --- | --- |
| Problem difficulty | Reasoning steps (RS), symbol complexity (SC), comprehension difficulty (CD) | Rated by Qwen2.5-Math-72B | Harder |
| Problem difficulty | Accuracy (ACC) | $\hat p = \frac{1}{K}\sum_{s=1}^{K} z_s$, where $z_s = 1$ if sample *s* is correct | **Easier** |
| Model surprisal | Sequence-level perplexity (SLP) | $\exp\left(-\frac{1}{T}\sum_{t} \ell_t\right)$ | Harder |
| Model surprisal | Token-level perplexity (TLP) | $\exp\left(\frac{1}{T}\sum_t H_t\right)$, with $H_t = -\sum_i q_{t,i}\ln q_{t,i}$ | Harder |
| Confidence margin | Logit gap (LG) | $\frac{1}{U}\sum_t \left(\ell_{t,(1)} - \ell_{t,(2)}\right)$ | **Easier** (more decisive) |
| Predictive uncertainty | Sequence-level entropy (SLE) | $\sum_t \left(-\sum_i q_{t,i}\log_2 q_{t,i}\right)$ | Harder |
| Predictive uncertainty | Token-level entropy (TLE) | $-\sum_i q_{t,i}\log_2 q_{t,i}$, averaged over positions | Harder |
| Decision variability | Variance of Acc@K (VACC) | $\hat p\,(1-\hat p)$ | Inconsistent (right about half the time) |

Two things worth noticing:

- **The metrics can disagree.** In the left panel below, two tokens split the probability 50/50: entropy is only 1 bit (fairly confident), but the logit gap is 0 (completely torn). In the middle panel, the top token clearly leads (gap 1.79), but entropy is higher (1.77 bits).
- **Token-level entropy is noisy.** Wang et al. (2025) measured token entropy in math reasoning chains and found that about half of all tokens have entropy below 0.01. Only about 20% have high entropy, and those are mostly "forking" words like *wait*, *however*, *thus*, and *suppose*, where the reasoning can branch. A problem's average token entropy is therefore driven by a few decision points. Jia et al. cite this to explain why TLE gives larger but less stable gains than sequence-level entropy. (Wang et al. compute entropy over the full vocabulary; Jia et al. use only the top 5 tokens.)
- **VACC isn't "easy vs. hard."** It is 0 for problems the model always solves *and* for problems it never solves, and it peaks for problems on the edge of the model's ability. Bengio et al. (2009) suggested exactly this as future work: choosing examples near the frontier of what the learner can currently do. VACC is one concrete way to measure that frontier.

![Left and middle: entropy and logit gap disagree on two token distributions. Right: VACC is an upside-down parabola peaking at ACC = 0.5](figures/metric_disagreement.png)

### Step 2: Sort into a curriculum
![The same 12 examples in six orderings: shuffle, forward, reverse, grouped forward, grouped reverse, single tier](figures/orderings.png)

**Careful with direction:** the paper's ↑ ("forward") always means *ascending score*. For ACC and LG a high score means easy, so ACC↑ actually trains **hard → easy**.

### Step 3: Fine-tune and evaluate
Each curriculum is used for supervised fine-tuning with the usual next-token (causal LM) loss. Every run uses **LoRA** (Hu et al., 2021) instead of full fine-tuning. LoRA freezes each pretrained weight matrix $W_0$ and learns a small update $BA$, where $B$ and $A$ have rank $r$, scaled by $\alpha / r$. $B$ starts at zero, so training begins exactly at the base model. Here $r = 64$ and $\alpha = 128$, so the update is scaled by 2. Hu et al. found that a rank as small as 1 was enough on their GPT-3 tasks, so 64 is generous. Training only these small matrices is what makes dozens of separate fine-tuning runs affordable. Other settings: learning rate 5e-5 with a cosine schedule, 3 epochs, and FlashAttention-2 and DeepSpeed ZeRO-2 for memory. The checkpoint with the lowest validation loss (checked every 25 steps) is evaluated on 512 problems from each benchmark.

### Pseudocode
```text
for each training problem x:
    repeat K = 20 times:
        sample an answer at temperature 0.7
        at every generated token record:
            log-prob of the chosen token          -> l_t
            log-probs of the top-5 candidates     -> used for q_t, entropy, logit gap
        record whether the final answer is correct -> z_s
    score[x] = metric averaged over the K samples

order = sort(problems, key=score)           # ascending = forward, descending = reverse
# grouped: split order into thirds, shuffle inside each, then concatenate
fine-tune the base model with LoRA on problems in `order`   # everything else fixed
evaluate the best-validation-loss checkpoint on 5 benchmarks
```

**Working code:** [`code/metrics.py`](code/metrics.py) implements every metric and ordering above, with each function citing its equation number in the paper. Run `python code/metrics.py` for a demo (numpy only, no GPU). [`code/README.md`](code/README.md) explains each function.

## 4. Results

![Heatmap of accuracy gains over the shuffled baseline for 3 models, 20 curricula, and 5 benchmarks; most cells are faded as within noise](figures/results_heatmap.png)

**1. Order alone can move accuracy a lot.** With the exact same data, Llama-8B on GSM8K goes from 62.5% to 70.9% with reverse reasoning steps (RS↓), and Gemma-4B on MetaMathQA goes from 51.2% to 60.2% with reverse VACC.

**2. There is no universal winner.** The best curriculum changes with the model and the benchmark. RS↓ is the top curriculum on four model-benchmark pairs for Mistral and Llama, but Gemma's winners are mostly VACC, plus entropy and perplexity. On MATH, the hardest benchmark, no curriculum beats Mistral-7B's shuffled baseline (the best only ties it). The paper's broad pattern: stronger models tend to prefer forward ordering on easier tasks, while weaker models and harder tasks lean toward reverse.

**3. Logit gap is the most direction-consistent metric.** LG↓ (high confidence first) beats the baseline on all five benchmarks for Gemma, for example +3.7 on ASDiv and +3.0 on MATH.

**4. Model-side and task-side metrics do different jobs.** According to the authors' training-dynamics analysis, model-side metrics (perplexity, entropy, logit gap) mainly change *how fast* training converges, while task-side metrics (ACC, VACC) mainly change *where it ends up*. Curriculum direction also affects the model's confidence and calibration, not just accuracy.

**But most differences are small.** Of the 300 results across all three models, **253 (84%) are within ±4.3 points of the baseline.** That is the 95% margin of error for a single accuracy on 512 questions ($1.96\sqrt{0.25/512}$). The faded cells in the heatmap fall in this range.

## 5. Our critique
**What the paper does well.** The controlled offline design is the right way to isolate the effect of order, and the five-family taxonomy gives future work a shared vocabulary for "difficulty."

**What we'd push back on:**

1. **Many gains are within noise.** Each setting is trained once, with no repeated seeds or error bars, and each benchmark has 512 questions. A 2-point gain could easily disappear with a different random seed. Since 84% of results are within the margin of error, some of the "patterns" may be noise.
2. **Some numbers look wrong.** Mistral-7B's VACC↑ row in Table 5 is identical, to two decimals, to its ACC↑ row in Table 1 (47.27, 63.87, 54.30, 35.55, 14.65), and the ↓ rows nearly match. The text also reports a "+7.6% on MBench" for Llama under TLE↑, but in Table 4 that gain is on GSM8K; on MBench, TLE↑ is 2.2 points *below* baseline.
3. **The five "dimensions" overlap.** VACC is a direct function of ACC ($\hat p(1-\hat p)$), and perplexity and entropy measure closely related properties of the same distribution. Calling them five complementary dimensions overstates their independence.
4. **Checkpoint selection may bias the comparison.** Picking the lowest-validation-loss checkpoint can stop a forward run before it has learned much from its hardest examples (see [Section 7](#7-question-for-you)).
5. **The fixed ranking can go stale.** Every difficulty score is computed once, from the *base* model, before training. But fine-tuning changes what the model finds easy: Wang et al. (2025) observe that supervised fine-tuning pushes the model's predictions toward a single confident answer. A problem that was "hard" at step 0 may be easy by epoch 2. Soviany et al. (2022) describe "self-paced" curricula that re-rank as the model learns; the paper's online experiments (Appendix E) try this, but they score below the offline baseline.
6. **GSM8K and MATH aren't fully out-of-distribution.** The paper calls them out-of-distribution, but MetaMathQA was generated from the GSM8K and MATH training sets (Yu et al., 2023). The test questions are new, but they come from the same sources and style as the training data. Only ASDiv and MBench are truly separate.
7. **Direction labels are confusing.** "Forward" means ascending score, which is easy → hard for most metrics but hard → easy for ACC and LG.
8. **Narrow scope.** Only math, only LoRA SFT (Hu et al. note that a low-rank update won't suit every task, so results may differ with full fine-tuning), only 4–8B base models, and the problem-difficulty ratings come from an LLM judge, not humans. The appendix's online curricula also score well below the offline shuffled baseline (for example, Llama GSM8K 44.7–56.6 vs. 62.5), which the paper doesn't discuss.

**When to use this in practice.** Reordering data costs nothing, so it's worth trying when you fine-tune a model. But test it on your own model and task with several seeds before trusting a small gain. Grouped curricula (sort into tiers, shuffle within each) are a safer default than a strict sort, because they keep a mix of problem types in every stretch of training. That matters given Soviany et al.'s warning that curricula can reduce data diversity, and Yu et al.'s finding that question diversity drove MetaMath's gains. In this paper reverse logit gap was the most consistent choice.

## 6. Interactive Curriculum Lab
**Open it here: [https://louisashowers.github.io/curriculum-learning-explained/](https://louisashowers.github.io/curriculum-learning-explained/)** (works on a phone or laptop; no install needed). The source is in [`docs/index.html`](docs/index.html).

Three short activities, about 10 minutes total:

1. **Metric explorer.** Set the model's probabilities for its top 5 next-token candidates and watch token entropy, perplexity, and logit gap update. You'll find cases where the metrics disagree about whether a token is "hard." A second panel shows how Acc@K and its variance (VACC) behave across 20 samples.
2. **Curriculum builder.** Reorder 12 sample math problems (with illustrative scores) by any metric and strategy: forward, reverse, grouped, or single tier. It also shows when "forward" actually means hard → easy.
3. **Results vs. noise.** The paper's real accuracies from Tables 1–5 as a heatmap of gains over the shuffled baseline. Turn on the noise filter to grey out results within ±4.3 points, the 95% margin of error for a score on 512 questions.

## 7. Question for you
Training runs for 3 epochs, and the authors keep whichever checkpoint (saved every 25 steps) has the **lowest validation loss**. Picture a **forward** curriculum, sorted easy → hard.

**What could go wrong with picking the checkpoint this way, and could it make forward look better or worse than it really is?**

<details>
<summary>Think about it first, then click for our answer</summary>

In a forward curriculum, the hardest problems come at the end of each pass through the data. When the model reaches them, its loss can rise for a while, because they don't look like the easy problems it just learned. If the lowest validation loss comes *before* that point, the reported checkpoint may never have really learned from its hardest examples.

So the comparison isn't purely about order. It's also about how much of the data each run effectively used. A reverse curriculum ends on easy data, so it doesn't have this problem in the same way, which could help explain why reverse often looks better on hard benchmarks like MATH. A fairer comparison would also report the final checkpoint, or pick checkpoints by accuracy on held-out problems from every difficulty tier.
</details>

## 8. References
1. **Jia et al. (2026).** *What Makes a Good Curriculum? Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning.* In Proceedings of ACL 2026 (Long Papers). [ACL Anthology 2026.acl-long.1591](https://aclanthology.org/2026.acl-long.1591/) · [authors' code](https://github.com/karpning/Curriculum_evaluation). The paper this repository explains.
2. **Bengio, Louradour, Collobert & Weston (2009).** *Curriculum Learning.* ICML 2009, pp. 41–48. [mlanthology](https://mlanthology.org/icml/2009/bengio2009icml-curriculum/). The original paper that named and formalized curriculum learning. Easy-first beat random and hard-to-easy order in their experiments, but they left the choice of ordering as an open question. Used in Sections 1 and 3 (the "frontier of ability" idea behind VACC).
3. **Soviany, Ionescu, Rota & Sebe (2022).** *Curriculum Learning: A Survey.* International Journal of Computer Vision 130(6), 1526–1565. [arXiv:2101.10382](https://arxiv.org/abs/2101.10382). A survey of nearly 200 curriculum papers. We use its account of how inconsistently difficulty is defined, its evidence that hard-to-easy sometimes wins, its warning that curricula can reduce data diversity, and its "vanilla" vs. "self-paced" distinction (Sections 1, 2, and 5).
4. **Hu et al. (2021).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685). The fine-tuning method used in every run. Explains what r = 64 and α = 128 mean, why dozens of training runs were affordable, and why results might differ with full fine-tuning (Sections 3 and 5).
5. **Yu et al. (2023).** *MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models.* ICLR 2024. [arXiv:2309.12284](https://arxiv.org/abs/2309.12284). Introduces MetaMathQA, the training set every curriculum reorders. It shows the data was generated from GSM8K and MATH training questions, which is the basis of our out-of-distribution critique, and that question diversity drove MetaMath's gains (Sections 2 and 5).
6. **Wang et al. (2025).** *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning.* NeurIPS 2025. [arXiv:2506.01939](https://arxiv.org/abs/2506.01939). Shows that only about 20% of tokens in a reasoning chain have high entropy and act as "forks." Explains why token-level entropy is a noisy difficulty signal, and supports our point that fine-tuning sharpens predictions so a fixed ranking can go stale (Sections 3 and 5).

## Repository layout
| Folder | What's inside |
| --- | --- |
| `code/` | Documented Python for computing each difficulty metric and building a curriculum |
| `figures/` | Diagrams and result charts; `make_figures.py` regenerates all of them |
| `docs/` | The interactive Curriculum Lab, served by GitHub Pages |
| `slides/` | Presentation deck (.pptx, editable) with speaker notes, plus a PDF copy |
