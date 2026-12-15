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
_To write._

## 2. What this paper adds
_To write._

## 3. How it works
_To write: the five difficulty metric families with equations, the pipeline diagram, and pseudocode. Documented code lives in [`code/`](code/)._

## 4. Results
_To write._

## 5. Our critique
_To write._

## 6. Interactive Curriculum Lab
**Open it here: [https://louisashowers.github.io/curriculum-learning-explained/](https://louisashowers.github.io/curriculum-learning-explained/)** (works on a phone or laptop; no install needed). The source is in [`docs/index.html`](docs/index.html).

Three short activities, about 10 minutes total:

1. **Metric explorer.** Set the model's probabilities for its top 5 next-token candidates and watch token entropy, perplexity, and logit gap update. You'll find cases where the metrics disagree about whether a token is "hard." A second panel shows how Acc@K and its variance (VACC) behave across 20 samples.
2. **Curriculum builder.** Reorder 12 sample math problems (with illustrative scores) by any metric and strategy: forward, reverse, grouped, or single tier. It also shows when "forward" actually means hard → easy.
3. **Results vs. noise.** The paper's real accuracies from Tables 1–5 as a heatmap of gains over the shuffled baseline. Turn on the noise filter to grey out results within ±4.3 points, the 95% margin of error for a score on 512 questions.

## 7. Question for you
_To write._

## 8. References
_To write: full paper citation plus at least two additional references, each with a sentence on why it helps._

## Repository layout
| Folder | What's inside |
| --- | --- |
| `code/` | Documented Python for computing each difficulty metric and building a curriculum |
| `notebooks/` | Colab notebook that runs the metrics on sample problems |
| `figures/` | Diagrams and result charts |
| `docs/` | The interactive Curriculum Lab, served by GitHub Pages |
