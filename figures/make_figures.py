"""Make every figure in this folder.   Run:  python make_figures.py   (needs numpy + matplotlib)

Results data is copied from Tables 1-5 of Jia et al. (ACL 2026).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, ACCENT = "#1c1c1a", "#6b6860", "#1f5f5b"
LOW, MID, HIGH = "#3a7ca5", "#c9a227", "#b5523b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cfc9bb",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1. pipeline
def pipeline():
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.2); ax.axis("off")
    steps = [
        ("20,000 math\nproblems", "MetaMathQA training set\n(never changes)"),
        ("Score each\nproblem", "5 metric families\nK = 20 samples, T = 0.7"),
        ("Sort into a\ncurriculum", "forward, reverse, grouped,\nsingle tier, or shuffle"),
        ("Fine-tune in\nthat order", "LoRA r = 64, 3 epochs\nsame settings every run"),
        ("Evaluate", "MMQA, ASDiv, GSM8K,\nMBench, MATH (512 each)"),
    ]
    w, gap, y = 2.2, 0.45, 1.75
    for i, (title, sub) in enumerate(steps):
        x = 0.15 + i * (w + gap)
        box = FancyBboxPatch((x, y), w, 1.65, boxstyle="round,pad=0.02,rounding_size=0.12",
                             fc="#e3efed" if i in (1, 2) else "#f4f1ea", ec=ACCENT if i in (1, 2) else "#cfc9bb", lw=1.5)
        ax.add_patch(box)
        ax.text(x + w / 2, y + 1.12, title, ha="center", va="center", fontsize=11, linespacing=1.15, weight="bold", color=INK)
        ax.text(x + w / 2, y + 0.42, sub, ha="center", va="center", fontsize=9, color=MUTED, linespacing=1.4)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.05, y + 0.78), xytext=(x + w + 0.05, y + 0.78),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    ax.text(0.15 + 1.5 * (w + gap) + w / 2, 1.2,
            "The only thing that changes between runs is the ORDER of the data (steps 2-3).",
            ha="center", fontsize=11, color=ACCENT, style="italic")
    fams = ["Problem difficulty (RS, SC, CD, ACC)", "Model surprisal (SLP, TLP)", "Confidence margin (LG)",
            "Predictive uncertainty (SLE, TLE)", "Decision variability (VACC)"]
    ax.text(0.15, 0.55, "Metric families:  " + "   ·   ".join(fams), fontsize=9.3, color=MUTED)
    ax.text(0.15, 3.85, "How the paper tests curriculum learning", fontsize=14, weight="bold", color=INK)
    save(fig, "pipeline.png")


# ---------------------------------------------------------------- 2. metrics on one token
def entropy_bits(q):
    q = np.asarray(q, float); q = q / q.sum(); q = q[q > 0]
    return float(-(q * np.log2(q)).sum())


def logit_gap(q):
    s = np.sort(np.asarray(q, float) / np.sum(q))[::-1]
    return float(np.log(s[0]) - np.log(s[1]))


def metric_disagreement():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    cases = [("Coin flip", [50, 50, 0, 0, 0]), ("Leaning", [60, 10, 10, 10, 10])]
    toks = ['"12"', '"1"', '"7"', '"13"', '"11"']
    for ax, (name, w) in zip(axes[:2], cases):
        q = np.array(w) / sum(w)
        ax.bar(toks, q, color=[ACCENT] + ["#9fbfbb"] * 4, width=0.65)
        ax.set_ylim(0, 1); ax.set_ylabel("probability (top-5, renormalized)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{name}\nentropy = {entropy_bits(q):.2f} bits    logit gap = {logit_gap(q):.2f}",
                     fontsize=11, color=INK)
    axes[0].text(0.5, 0.82, "lower entropy (looks easier)\nbut zero gap (looks hardest)", transform=axes[0].transAxes,
                 ha="center", fontsize=9, color=HIGH)
    axes[1].text(0.55, 0.82, "higher entropy (looks harder)\nbut a clear leader (looks easier)", transform=axes[1].transAxes,
                 ha="center", fontsize=9, color=HIGH)
    ax = axes[2]
    p = np.linspace(0, 1, 200)
    ax.plot(p, p * (1 - p), color=ACCENT, lw=2.5)
    for k, lab in [(0, "never right"), (10, "right half\nthe time"), (20, "always right")]:
        pp = k / 20
        ax.plot(pp, pp * (1 - pp), "o", color=HIGH, ms=8, zorder=3)
        ax.annotate(f"{k}/20: {lab}", (pp, pp * (1 - pp)), textcoords="offset points",
                    xytext={0: (8, 14), 10: (0, 12), 20: (-8, 14)}[k], ha={0: "left", 10: "center", 20: "right"}[k], fontsize=9, color=INK)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(0, 0.32)
    ax.set_xlabel("ACC = fraction of 20 samples correct (p̂)"); ax.set_ylabel("VACC = p̂(1 − p̂)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Decision variability peaks at the\nedge of the model's ability", fontsize=11, color=INK)
    fig.tight_layout(w_pad=2.5)
    save(fig, "metric_disagreement.png")


# ---------------------------------------------------------------- 3. orderings
def orderings():
    rng = np.random.default_rng(3)
    scores = np.sort(rng.uniform(0.1, 1.0, 12))
    tiers = np.repeat([0, 1, 2], 4)
    colors = np.array([LOW, MID, HIGH])
    idx = np.arange(12)

    def grouped(rev):
        parts = [rng.permutation(idx[tiers == t]) for t in (0, 1, 2)]
        return np.concatenate(parts[::-1] if rev else parts)

    orders = [("Shuffle (baseline)", rng.permutation(idx)), ("Forward ↑", idx), ("Reverse ↓", idx[::-1]),
              ("Grouped ↑", grouped(False)), ("Grouped ↓", grouped(True)), ("Single tier (high third)", idx[tiers == 2])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), sharey=True)
    for ax, (name, o) in zip(axes.flat, orders):
        ax.bar(range(len(o)), scores[o], color=colors[tiers[o]], width=0.8)
        ax.set_xlim(-0.7, 11.7); ax.set_ylim(0, 1.05)
        ax.set_title(name, fontsize=11.5, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel("training order →", fontsize=9, color=MUTED)
    fig.suptitle("Same 12 examples, six orderings (bar height = difficulty score)", fontsize=13, weight="bold", x=0.02, ha="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LOW, MID, HIGH)]
    fig.legend(handles, ["low third of scores", "middle third", "high third"], loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, "orderings.png")


# ---------------------------------------------------------------- 4. results heatmap
BENCH = ["MMQA", "ASDiv", "GSM8K", "MBench", "MATH"]
BASE = {"Gemma-4B": [51.17, 73.44, 53.52, 35.35, 21.68], "Mistral-7B": [54.30, 68.55, 60.35, 36.72, 18.75],
        "Llama-8B": [59.57, 74.02, 62.50, 38.09, 18.55]}
R = {
 "Gemma-4B": {"RS↑": [54.49, 75.78, 54.30, 35.77, 25.78], "RS↓": [53.91, 75.39, 56.05, 30.27, 19.53], "SC↑": [52.73, 76.37, 55.86, 37.50, 24.80], "SC↓": [51.37, 77.34, 53.52, 30.27, 24.02], "CD↑": [48.63, 76.17, 52.34, 33.01, 21.88], "CD↓": [50.59, 76.56, 54.10, 32.42, 20.90], "ACC↑": [58.59, 75.20, 56.25, 28.32, 24.61], "ACC↓": [56.64, 77.15, 57.42, 36.52, 23.63], "SLP↑": [56.84, 75.20, 56.84, 32.42, 24.41], "SLP↓": [48.63, 73.44, 52.15, 31.45, 24.02], "TLP↑": [53.12, 75.59, 54.30, 38.48, 22.85], "TLP↓": [46.09, 71.88, 49.02, 33.79, 20.70], "LG↑": [52.73, 75.20, 53.52, 35.55, 24.61], "LG↓": [54.30, 77.15, 57.03, 38.09, 24.72], "SLE↑": [53.71, 75.59, 55.86, 34.57, 24.22], "SLE↓": [53.52, 78.52, 55.47, 33.40, 23.63], "TLE↑": [53.52, 75.78, 56.05, 35.16, 22.85], "TLE↓": [50.59, 75.59, 53.91, 31.45, 25.79], "VACC↑": [56.25, 76.56, 57.42, 31.45, 26.17], "VACC↓": [60.16, 75.39, 58.40, 36.72, 24.41]},
 "Mistral-7B": {"RS↑": [50.59, 74.22, 59.77, 36.91, 16.41], "RS↓": [60.16, 73.24, 65.62, 38.09, 17.58], "SC↑": [51.37, 71.68, 55.66, 39.45, 16.41], "SC↓": [50.59, 72.85, 59.57, 37.89, 16.99], "CD↑": [52.15, 72.85, 57.81, 36.72, 16.21], "CD↓": [53.76, 73.63, 62.30, 38.12, 16.80], "ACC↑": [47.27, 63.87, 54.30, 35.55, 14.65], "ACC↓": [52.15, 71.48, 60.35, 36.52, 16.80], "SLP↑": [51.17, 72.27, 57.81, 40.23, 17.38], "SLP↓": [52.73, 73.24, 63.09, 40.43, 17.19], "TLP↑": [53.32, 70.70, 62.70, 40.04, 18.55], "TLP↓": [54.49, 73.24, 60.55, 39.43, 16.21], "LG↑": [55.27, 74.22, 60.16, 40.04, 16.21], "LG↓": [52.24, 70.12, 59.96, 40.23, 17.97], "SLE↑": [54.49, 72.27, 59.57, 38.87, 14.84], "SLE↓": [52.73, 74.02, 59.96, 39.94, 18.75], "TLE↑": [54.66, 70.70, 60.16, 40.21, 16.80], "TLE↓": [50.00, 73.24, 60.74, 40.43, 16.98], "VACC↑": [47.27, 63.87, 54.30, 35.55, 14.65], "VACC↓": [55.15, 71.48, 60.67, 36.92, 16.80]},
 "Llama-8B": {"RS↑": [54.49, 77.34, 60.35, 35.74, 21.88], "RS↓": [63.67, 77.73, 70.90, 38.67, 20.31], "SC↑": [61.72, 75.78, 64.95, 38.48, 20.90], "SC↓": [59.79, 74.61, 64.85, 37.70, 17.77], "CD↑": [49.61, 71.09, 57.33, 31.64, 19.74], "CD↓": [52.93, 76.95, 62.89, 36.33, 19.13], "ACC↑": [56.25, 76.17, 60.16, 36.91, 21.02], "ACC↓": [55.86, 78.71, 65.04, 36.52, 20.51], "SLP↑": [57.23, 76.76, 65.43, 42.04, 20.90], "SLP↓": [50.98, 72.66, 60.16, 40.04, 18.36], "TLP↑": [58.40, 77.15, 67.77, 33.20, 21.09], "TLP↓": [58.98, 75.39, 66.02, 36.72, 24.02], "LG↑": [56.25, 77.93, 69.92, 34.77, 19.73], "LG↓": [58.79, 75.39, 66.80, 38.48, 21.68], "SLE↑": [58.98, 79.49, 61.91, 39.45, 21.29], "SLE↓": [56.25, 74.02, 62.89, 34.96, 21.88], "TLE↑": [58.01, 72.85, 70.12, 35.94, 23.83], "TLE↓": [55.47, 76.95, 56.84, 36.72, 22.46], "VACC↑": [56.05, 76.76, 63.28, 35.16, 19.53], "VACC↓": [63.09, 78.91, 60.97, 41.02, 21.48]},
}
NOISE = 1.96 * np.sqrt(0.25 / 512) * 100   # ~4.33 points


def results_heatmap():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#c0453a", "#f4f1ea", "#2f6db5"])
    keys = list(R["Gemma-4B"].keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 9.2), sharey=True)
    for ax, model in zip(axes, R):
        G = np.array([np.array(R[model][k]) - np.array(BASE[model]) for k in keys])
        ax.imshow(G, cmap=cmap, vmin=-9, vmax=9, aspect="auto")
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                g = G[i, j]; noisy = abs(g) < NOISE
                if noisy:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", alpha=0.62, lw=0))
                ax.text(j, i, f"{g:+.1f}", ha="center", va="center", fontsize=8.5,
                        color=("#9a968c" if noisy else ("white" if abs(g) > 5 else INK)),
                        weight="normal" if noisy else "bold")
        if model == "Mistral-7B":
            r = keys.index("VACC↑")
            ax.add_patch(plt.Rectangle((-.5, r - .5), 5, 1, fill=False, ec=INK, lw=1.6, ls="--"))
        ax.set_xticks(range(5), BENCH, fontsize=10)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(keys)), keys, fontsize=10)
        for b in range(2, len(keys), 2):
            ax.axhline(b - .5, color="white", lw=2)
        n_out = int((np.abs(G) >= NOISE).sum())
        ax.set_title(f"{model}\n{n_out} of {G.size} results outside ±{NOISE:.1f}", fontsize=12, color=INK, pad=28)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Accuracy gain over the shuffled baseline (percentage points). Faded = within the ±4.3-point margin of error.",
                 fontsize=12.5, x=0.02, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.02, 0.005, "↑ = sorted ascending (forward), ↓ = descending (reverse). Dashed box: Mistral VACC↑ is identical to Mistral ACC↑ "
             "in the paper (likely copy error).\nData: Jia et al., ACL 2026, Tables 1–5. Each benchmark has 512 questions; one training run per setting.",
             fontsize=9.5, color=MUTED)
    save(fig, "results_heatmap.png")


if __name__ == "__main__":
    pipeline(); metric_disagreement(); orderings(); results_heatmap()
