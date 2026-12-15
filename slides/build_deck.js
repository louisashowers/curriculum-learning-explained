// Builds slides/curriculum_presentation.pptx.  Run: node build_deck.js
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "Curriculum Lab",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C1C1A", lt1: "FFFFFF", dk2: "1F5F5B", lt2: "EEF4F3",
    accent1: "1F5F5B", accent2: "B5523B", accent3: "C9A227", accent4: "3A7CA5",
    accent5: "6B6860", accent6: "2F6DB5", hlink: "1F5F5B", folHlink: "6B6860",
  },
};
const FIG = (f) => path.join(__dirname, "..", "figures", f);

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.title = "What Makes a Good Curriculum?";
pres.author = "Louisa Showers and Carleigh Steel";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts
pres.defineSlideMaster({
  title: "DARK_TITLE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.6, fontSize: 34, bold: true, color: C.background1, valign: "bottom", align: "left", fontFace: "Cambria" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.1, w: 8.8, h: 1.6, fontSize: 16, color: "DDE9E7", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 28, bold: true, color: C.text2, valign: "middle", fontFace: "Cambria" }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.25, w: 0.5, h: 0.25, fontSize: 10, color: "6B6860" },
});

let n = 0;
function content(title, section, speaker) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addText(speaker, { x: 7.6, y: 5.22, w: 1.5, h: 0.3, fontSize: 10, color: "6B6860", align: "right", isTextBox: true, objectName: "Speaker" });
  return s;
}
function badge(s, x, y, label, color, size = 0.42) {
  s.addShape(pres.shapes.OVAL, { x, y, w: size, h: size, fill: { color }, line: { color }, objectName: "Badge " + label });
  s.addText(String(label), { x, y, w: size, h: size, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
function card(s, x, y, w, h, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill } });
}

// ================= Section 1: Problem
pres.addSection({ title: "1. Problem and contribution" });
let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "1. Problem and contribution" });
s.addText("What Makes a Good Curriculum?", { placeholder: "title" });
s.addText([
  { text: "Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning", options: { breakLine: true } },
  { text: "Jia et al., ACL 2026", options: { breakLine: true, italic: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Louisa Showers & Carleigh Steel  ·  DS 6340  ·  Vanderbilt", options: { fontSize: 13 } },
], { placeholder: "body" });
s.addNotes("LOUISA: Hi, I'm Louisa, and I'm Carleigh. We're presenting What Makes a Good Curriculum?, an ACL 2026 paper about whether the order of training data changes how well a language model learns math.");

// Slide 2: the idea
s = content("Same data, only the order changes", "1. Problem and contribution", "Louisa");
const steps = [["2 + 3 × 4", C.accent4, 0.9], ["Word problems", C.accent3, 1.6], ["Algebra", C.accent3, 2.3], ["Integrals", C.accent2, 3.0]];
steps.forEach(([t, col, h], i) => {
  const x = 0.6 + i * 1.15, y = 4.6 - h;
  s.addShape(pres.shapes.RECTANGLE, { x, y, w: 1.0, h, fill: { color: col }, line: { color: col }, objectName: "Step " + (i + 1) });
  s.addText(t, { x: x - 0.05, y: y - 0.42, w: 1.1, h: 0.38, fontSize: 12, bold: true, color: C.text1, align: "center", isTextBox: true });
});
s.addText("easy  →  hard", { x: 0.6, y: 4.68, w: 4.45, h: 0.35, fontSize: 13, color: "6B6860", align: "center", italic: true, isTextBox: true });
s.addText([
  { text: "Curriculum learning", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Sort the training set by difficulty, then fine-tune in that order. Nothing else about the data changes.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Bengio et al. (2009)", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Named the idea. Easy-first beat random and hard-first in their experiments, but they had no general rule for choosing the order.", options: {} },
], { x: 5.6, y: 1.35, w: 3.9, h: 3.4, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, paraSpaceAfter: 4 });
s.addNotes("LOUISA: When people learn math, nobody starts with integrals. We start with addition and build up. Curriculum learning applies that idea to models: take your training set, sort it from easy to hard, and fine-tune in that order. The data doesn't change, only the order. The idea goes back to Bengio and colleagues in 2009. Easy-first beat both random order and hard-first in their experiments, but they admitted they had no general rule for choosing the order.");

// Slide 3: why prior results conflict
s = content("Why earlier results conflict", "1. Problem and contribution", "Louisa");
const probs = [
  ["\"Difficulty\" means something different in every paper", "Sentence length, word rarity, model loss, uncertainty, LLM ratings (Soviany et al., 2022)"],
  ["Training setups differ", "Different models, datasets, and hyperparameters, so the effect of order can't be isolated"],
  ["Online and RL curricula add confounds", "When the order changes during training, ordering effects mix with reward and optimization effects"],
];
probs.forEach(([h, b], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.35, 2.85, 3.3);
  badge(s, x + 0.25, 1.6, i + 1, C.accent2);
  s.addText(h, { x: x + 0.2, y: 2.15, w: 2.45, h: 0.95, fontSize: 15, bold: true, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  s.addText(b, { x: x + 0.2, y: 3.1, w: 2.45, h: 1.45, fontSize: 13, color: "3B3A36", valign: "top", isTextBox: true, margin: 0 });
});
s.addText("Soviany et al.'s survey of ~200 papers also finds settings where hard → easy wins.", { x: 0.5, y: 4.78, w: 7.2, h: 0.35, fontSize: 12, italic: true, color: "6B6860", isTextBox: true, margin: 0 });
s.addNotes("LOUISA: The problem is that the research since then is a mess. A 2022 survey of almost 200 curriculum papers found difficulty defined by everything from sentence length to word rarity to model loss, and some settings where hard-to-easy actually worked better. Each paper also used different models and setups, and many used online or reinforcement-learning curricula, where the order changes during training based on rewards. So when a result disagreed, you couldn't tell if it was the ordering or everything else.");

// Slide 4: contribution / pipeline
s = content("This paper: a controlled, offline test", "1. Problem and contribution", "Louisa");
s.addImage({ path: FIG("pipeline.png"), x: 0.5, y: 1.2, w: 9.0, h: 2.67, objectName: "Pipeline diagram", altText: "Pipeline: 20K MetaMathQA problems, score each, sort into a curriculum, LoRA fine-tune, evaluate on 5 benchmarks" });
const facts = [["3", "base models", "Gemma3-4B, Mistral-7B, Llama3.1-8B"], ["20K", "training problems", "MetaMathQA (Yu et al., 2023)"], ["5", "benchmarks", "in-distribution to competition math"]];
facts.forEach(([big, lab, sub], i) => {
  const x = 0.6 + i * 3.0;
  s.addText(big, { x, y: 4.0, w: big.length > 1 ? 1.1 : 0.55, h: 0.7, fontSize: 32, bold: true, color: C.accent2, fontFace: "Cambria", isTextBox: true, margin: 0 });
  s.addText([{ text: lab, options: { bold: true, breakLine: true } }, { text: sub, options: { fontSize: 11, color: "6B6860" } }],
    { x: x + (big.length > 1 ? 1.1 : 0.55), y: 4.0, w: 2.0, h: 0.75, fontSize: 13, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
});
s.addNotes("LOUISA: This paper's contribution is a clean, controlled test. They take 20,000 math problems from MetaMathQA and fine-tune three base models: Gemma 3 4B, Mistral 7B, and Llama 3.1 8B. Every run uses the same data, the same LoRA fine-tuning, and the same hyperparameters. The only thing that changes is the order. They also ask what difficulty should even mean, and test five families of metrics. Headline: order matters, but there's no single best curriculum. Carleigh's going to show how they measure difficulty.");

// ================= Section 2: How it works
pres.addSection({ title: "2. How it works" });
s = content("Five ways to measure \"difficulty\"", "2. How it works", "Carleigh");
const fams = [
  ["Problem difficulty", "RS · SC · CD · ACC", "How hard the problem looks (rated by Qwen2.5-Math-72B), and Acc@K"],
  ["Model surprisal", "SLP · TLP", "Perplexity: how surprised the model is by its own answer"],
  ["Confidence margin", "LG", "Logit gap: how far the top token leads the runner-up"],
  ["Predictive uncertainty", "SLE · TLE", "Entropy: how spread out the top-5 probabilities are"],
  ["Decision variability", "VACC", "Variance of Acc@K: is the model inconsistent?"],
];
fams.forEach(([h, ab, b], i) => {
  const y = 1.25 + i * 0.78;
  card(s, 0.5, y, 9.0, 0.66, i >= 1 && i <= 3 ? C.background2 : "F4F1EA");
  badge(s, 0.65, y + 0.12, i + 1, i >= 1 && i <= 3 ? C.text2 : C.accent2);
  s.addText(h, { x: 1.25, y, w: 2.5, h: 0.66, fontSize: 15, bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  s.addText(ab, { x: 3.6, y, w: 1.95, h: 0.66, fontSize: 13, color: C.text2, fontFace: "Courier New", bold: true, valign: "middle", isTextBox: true, margin: 0 });
  s.addText(b, { x: 5.6, y, w: 3.8, h: 0.66, fontSize: 13, color: "3B3A36", valign: "middle", isTextBox: true, margin: 0 });
});
s.addText("Teal rows come straight from the LM head's softmax output.", { x: 0.5, y: 5.17, w: 6.5, h: 0.3, fontSize: 11, italic: true, color: "6B6860", isTextBox: true, margin: 0 });
s.addNotes("CARLEIGH: The method has three steps: score every problem, sort by that score, fine-tune in that order. The interesting part is scoring. The paper groups difficulty metrics into five families. (Read the five.) Families 2 through 4 come straight from the LM head: at every position the model outputs logits, softmax turns them into probabilities, and the paper keeps the top 5 candidates. They sample each problem 20 times at temperature 0.7 and average.");

// Slide: equations
s = content("Each metric summarizes the top-5 probabilities", "2. How it works", "Carleigh");
const eqs = [
  ["Perplexity", "SLP = exp( −(1/T) Σₜ ℓₜ )", "ℓₜ = log-prob of the token the model chose"],
  ["Token entropy", "TLEₜ = −Σᵢ qₜ,ᵢ log₂ qₜ,ᵢ", "qₜ,ᵢ = top-5 probabilities, renormalized"],
  ["Logit gap", "LG = (1/U) Σₜ ( ℓₜ,₍₁₎ − ℓₜ,₍₂₎ )", "top choice minus runner-up"],
  ["Decision variability", "VACC = p̂ (1 − p̂)", "p̂ = fraction of 20 samples correct"],
];
eqs.forEach(([h, eq, note], i) => {
  const x = 0.5 + (i % 2) * 4.6, y = 1.3 + Math.floor(i / 2) * 1.85;
  card(s, x, y, 4.4, 1.65);
  s.addText(h, { x: x + 0.25, y: y + 0.15, w: 3.9, h: 0.35, fontSize: 14, bold: true, color: C.text2, isTextBox: true, margin: 0 });
  s.addText(eq, { x: x + 0.25, y: y + 0.55, w: 3.9, h: 0.5, fontSize: 17, color: C.text1, fontFace: "Cambria Math", isTextBox: true, margin: 0 });
  s.addText(note, { x: x + 0.25, y: y + 1.1, w: 3.9, h: 0.4, fontSize: 12, color: "6B6860", isTextBox: true, margin: 0 });
});
s.addNotes("CARLEIGH: Perplexity uses the log-probability of each token the model actually chose. Entropy measures how spread out the top-5 distribution is at each token. The logit gap is the difference between the top two choices. And decision variability only needs right-or-wrong outcomes. VACC is zero if the model always gets a problem right or always wrong, and it peaks when the model is right half the time. Bengio's 2009 paper suggested training near that frontier as future work, and VACC is one way to measure it.");

// Slide: metrics disagree
s = content("The metrics can disagree about the same token", "2. How it works", "Carleigh");
s.addImage({ path: FIG("metric_disagreement.png"), x: 0.5, y: 1.2, w: 9.0, h: 2.69, objectName: "Metric disagreement figure", altText: "Coin flip: entropy 1.00 bits, logit gap 0. Leaning: entropy 1.77 bits, logit gap 1.79. VACC parabola peaking at 0.5" });
s.addText([
  { text: "Coin flip: ", options: { bold: true } }, { text: "low entropy says easy, zero gap says hardest.   ", options: {} },
  { text: "VACC: ", options: { bold: true } }, { text: "0 for problems always solved and never solved.", options: {} },
], { x: 0.5, y: 4.15, w: 9.0, h: 0.6, fontSize: 14, color: C.text1, isTextBox: true, margin: 0 });
s.addText("Token entropy is noisy: only ~20% of reasoning tokens are high-entropy \"forks\" like wait, thus, suppose (Wang et al., 2025).", { x: 0.5, y: 4.75, w: 8.6, h: 0.4, fontSize: 12, italic: true, color: "6B6860", isTextBox: true, margin: 0 });
s.addNotes("CARLEIGH: These metrics don't always agree. On the left, two tokens split 50/50: entropy is only 1 bit, so it looks fairly easy, but the logit gap is zero, so by confidence margin it's as hard as it gets. That's why the paper tests five families instead of one. (Optional) Token entropy is also noisy, because only about 20% of tokens in a reasoning chain are high-entropy decision points.");

// Slide: orderings + LoRA
s = content("Sort, then fine-tune with LoRA", "2. How it works", "Carleigh");
s.addImage({ path: FIG("orderings.png"), x: 0.5, y: 1.15, w: 5.8, h: 2.51, objectName: "Orderings figure", altText: "Six orderings of the same 12 examples: shuffle, forward, reverse, grouped forward, grouped reverse, single tier" });
card(s, 6.6, 1.15, 2.9, 3.95);
s.addText([
  { text: "Training: LoRA", options: { bold: true, color: C.text2, fontSize: 15, breakLine: true } },
  { text: "Frozen weights W₀ plus a small low-rank update BA (Hu et al., 2021). Connects to transfer learning from class.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 6 } },
  { text: "r = 64, α = 128, 3 epochs, same settings every run", options: { breakLine: true, color: "6B6860" } },
  { text: " ", options: { breakLine: true, fontSize: 6 } },
  { text: "Careful: ", options: { bold: true, color: C.accent2 } },
  { text: "↑ means ascending score. For ACC and LG, high = easy, so ↑ is actually hard → easy.", options: {} },
], { x: 6.8, y: 1.3, w: 2.55, h: 3.7, fontSize: 13, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
s.addText("Baseline = random shuffle. Grouped = sort into thirds, shuffle inside each third.", { x: 0.5, y: 3.85, w: 5.8, h: 0.6, fontSize: 13, color: "3B3A36", isTextBox: true, margin: 0 });
s.addNotes("CARLEIGH: Once every problem has a score, they test several orderings: forward, sorted ascending; reverse, descending; grouped versions, where they split the data into thirds, shuffle inside each third, then go low to high or high to low; and single-tier. The baseline is a random shuffle. For training, every run uses LoRA, which connects to transfer learning from class: the original weights stay frozen and the model only learns a small low-rank update. That's what makes dozens of runs affordable.");

// Slide: code
s = content("Our code: metrics.py", "2. How it works", "Louisa");
const code = [
  "def token_level_entropy(c):",
  "    q = softmax(c.topk_logprobs)        # top-5, renormalized",
  "    H = -(q * log2(q)).sum(axis=1)      # bits, per position",
  "    return H.mean()                     # one score per answer",
  "",
  "def build_curriculum(examples, scores, strategy):",
  "    order = argsort(scores)             # ascending = forward",
  "    if strategy == \"reverse\": order = order[::-1]",
  "    if strategy == \"group_forward\":",
  "        thirds = split(order, 3)        # low, medium, high",
  "        order = concat(shuffle(t) for t in thirds)",
  "    return [examples[i] for i in order]",
];
card(s, 0.5, 1.2, 6.3, 3.85, "F4F1EA");
s.addText(code.join("\n"), { x: 0.7, y: 1.35, w: 6.0, h: 3.6, fontSize: 11.5, fontFace: "Courier New", color: C.text1, valign: "top", isTextBox: true, margin: 0 });
s.addText([
  { text: "Every metric + every ordering", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Each function cites its equation in the paper.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Run the demo", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "python code/metrics.py", options: { fontFace: "Courier New", fontSize: 12, breakLine: true } },
  { text: "No GPU needed.", options: {} },
], { x: 7.1, y: 1.3, w: 2.4, h: 3.6, fontSize: 13, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
s.addNotes("LOUISA (code walkthrough, ~1 min): We implemented every metric in our repo, in metrics.py. Here's token-level entropy: we take the top-5 log-probs at each position, renormalize them with a softmax, compute entropy in bits, and average over positions. And here's build_curriculum: it sorts problem indices by score, and for the grouped version splits them into thirds and shuffles inside each one. (Switch to terminal: python code/metrics.py.) Notice VACC is highest for the dice problem, the one the model gets right half the time. Let me show you that in our interactive tool.");

// ================= Section 3: Demo
pres.addSection({ title: "3. Curriculum Lab demo" });
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "3. Curriculum Lab demo" });
s.addText("Try it: Curriculum Lab", { placeholder: "title" });
s.addText([
  { text: "louisashowers.github.io/curriculum-learning-explained", options: { bold: true, breakLine: true, hyperlink: { url: "https://louisashowers.github.io/curriculum-learning-explained/" } } },
  { text: "1  Metric explorer     2  Curriculum builder     3  Results vs. noise", options: { fontSize: 14 } },
], { placeholder: "body" });
s.addNotes("LOUISA: Switch to the live Lab here (about 2 minutes). Activity 1: click Confident, then Coin flip. Entropy 1 bit, logit gap 0: two metrics, opposite answers. Activity 2: order by TLE forward, switch to LG, then grouped forward. Point out that forward means low to high score, so ACC forward is actually hard to easy. Activity 3: show the heatmap, then turn on Grey out noise. Hand off: Carleigh will explain what's left.");

// ================= Section 4: Results
pres.addSection({ title: "4. Results" });
s = content("Order alone can move accuracy a lot", "4. Results", "Carleigh");
const stats = [["+8.4", "Llama-8B on GSM8K", "62.5% → 70.9%, reverse reasoning steps"], ["+9.0", "Gemma-4B in-distribution", "51.2% → 60.2%, reverse VACC"], ["0", "Mistral-7B on MATH", "no curriculum beats the shuffle"]];
stats.forEach(([big, lab, sub], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.3, 2.85, 2.3);
  s.addText(big, { x: x + 0.2, y: 1.45, w: 2.45, h: 0.95, fontSize: 48, bold: true, fontFace: "Cambria", color: i < 2 ? C.accent6 : C.accent2, isTextBox: true, margin: 0 });
  s.addText([{ text: lab, options: { bold: true, breakLine: true } }, { text: sub, options: { fontSize: 12, color: "6B6860" } }],
    { x: x + 0.2, y: 2.45, w: 2.45, h: 1.05, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
});
s.addText([
  { text: "No universal winner. ", options: { bold: true, color: C.text2 } },
  { text: "Stronger models tend to prefer forward on easier tasks; weaker models and harder tasks lean reverse. Logit gap (reverse) was the most consistent. Model-side metrics change how fast training converges; task-side metrics change where it ends up.", options: {} },
], { x: 0.5, y: 3.85, w: 9.0, h: 1.2, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
s.addNotes("CARLEIGH: The first result is that order alone really does change accuracy. Llama 8B on GSM8K goes from 62.5% to 70.9% with a reverse reasoning-steps curriculum, and Gemma 4B in-distribution goes from 51.2% to 60.2% with reverse VACC. Same data. The second result: no universal winner. Reverse reasoning steps is the top curriculum four times for Llama and Mistral, but Gemma's winners are mostly VACC, plus entropy and perplexity. And for Mistral on MATH, none of the twenty curricula beat the shuffle. Logit gap was the most direction-consistent, with reverse giving steady gains. Model-side metrics mostly change how fast training converges; task-side metrics change the final accuracy.");

s = content("But 84% of results are within noise", "4. Results", "Carleigh");
s.addImage({ path: FIG("results_heatmap.png"), x: 0.5, y: 1.15, w: 5.6, h: 3.85, objectName: "Results heatmap", altText: "Heatmap of gains over baseline for 3 models, 20 curricula, 5 benchmarks; most cells faded as within noise" });
s.addText("253", { x: 6.5, y: 1.3, w: 3.0, h: 1.0, fontSize: 60, bold: true, fontFace: "Cambria", color: C.accent2, isTextBox: true, margin: 0 });
s.addText([
  { text: "of 300 results are within ±4.3 points of the baseline", options: { bold: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "±4.3 = 95% margin of error for one score on 512 questions: 1.96 × √(0.25 / 512)", options: { fontSize: 12, color: "6B6860", breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "One training run per setting, no seeds or error bars.", options: { fontSize: 13 } },
], { x: 6.5, y: 2.35, w: 3.0, h: 2.6, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
s.addNotes("CARLEIGH: But here's the catch. Of the 300 results across all three models, 253, about 84%, are within 4.3 points of the baseline. That's the 95% margin of error for a single score on 512 questions. Louisa's going to talk about what that means.");

// ================= Section 5: Critique
pres.addSection({ title: "5. Critique and application" });
s = content("Where we'd push back", "5. Critique and application", "Louisa");
const crit = [
  ["Gains often within noise", "One run per setting, 512 questions per benchmark, no error bars."],
  ["Some numbers look copied", "Mistral VACC↑ = ACC↑ exactly. Text says +7.6 on MBench; Table 4 puts it on GSM8K."],
  ["\"Out-of-distribution\" is a stretch", "MetaMathQA was generated from GSM8K and MATH training questions (Yu et al., 2023)."],
  ["Checkpoint selection", "Lowest-validation-loss checkpoint may stop before the hardest examples."],
];
crit.forEach(([h, b], i) => {
  const x = 0.5 + (i % 2) * 4.6, y = 1.25 + Math.floor(i / 2) * 1.75;
  card(s, x, y, 4.4, 1.55);
  badge(s, x + 0.2, y + 0.2, i + 1, C.accent2);
  s.addText(h, { x: x + 0.8, y: y + 0.18, w: 3.45, h: 0.45, fontSize: 15, bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  s.addText(b, { x: x + 0.8, y: y + 0.65, w: 3.45, h: 0.8, fontSize: 13, color: "3B3A36", valign: "top", isTextBox: true, margin: 0 });
});
s.addText("Also: narrow scope (math only, LoRA SFT only, 4–8B models); difficulty is ranked once from the base model and never updated.", { x: 0.5, y: 4.85, w: 8.6, h: 0.35, fontSize: 12, italic: true, color: "6B6860", isTextBox: true, margin: 0 });
s.addNotes("LOUISA: We think the paper asks the right question and has a clean design, but there are four things we'd push back on. 1) Many differences are within noise: about ±4 points, one run per setting. 2) Some numbers look copied: Mistral's forward VACC row is identical to its forward accuracy row: 47.27, 63.87, 54.30, 35.55, 14.65. And the text says Llama gained 7.6 points on MBench with forward token entropy, but in Table 4 that gain is on GSM8K. 3) Out-of-distribution is a stretch: the MetaMath paper shows the training set was generated from GSM8K's and MATH's own training questions. 4) Checkpoint selection: we'll come back to this. The scope is also narrow.");

s = content("If you fine-tune a model", "5. Critique and application", "Louisa");
const tips = [["Try reordering", "It's free: same data, same compute."], ["Test with several seeds", "Don't trust a 2-point gain from one run."], ["Prefer grouped curricula", "Shuffling within tiers keeps data diverse (Soviany et al., 2022; Yu et al., 2023)."]];
tips.forEach(([h, b], i) => {
  const y = 1.35 + i * 1.2;
  badge(s, 0.6, y + 0.1, i + 1, C.text2, 0.55);
  s.addText(h, { x: 1.4, y, w: 7.5, h: 0.45, fontSize: 20, bold: true, color: C.text1, isTextBox: true, margin: 0 });
  s.addText(b, { x: 1.4, y: y + 0.45, w: 7.5, h: 0.45, fontSize: 15, color: "3B3A36", isTextBox: true, margin: 0 });
});
s.addNotes("LOUISA: So how would you actually use this? If you're fine-tuning a model, data order is a free setting. But test it on your own model and task, with a few seeds, before trusting a small gain. Grouped curricula, where you shuffle within difficulty tiers, are a safer choice than a strict sort. Carleigh has a question for you.");

// ================= Section 6: Question
pres.addSection({ title: "6. Question for you" });
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "6. Question for you" });
s.addText("Question for you", { placeholder: "title" });
s.addText([
  { text: "The authors keep the checkpoint with the lowest validation loss (checked every 25 steps).", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "In a forward (easy → hard) curriculum, what could go wrong? Could it make forward look better or worse than it is?", options: { bold: true, color: "FFFFFF" } },
], { placeholder: "body" });
s.addNotes("CARLEIGH: Here's a question to think about. Training runs for 3 epochs, and the authors save a checkpoint every 25 steps. At the end they keep whichever has the lowest validation loss. Picture a forward curriculum, sorted easy to hard. What could go wrong with picking the checkpoint this way? Think about where in the training order the model is when its validation loss is lowest. [PAUSE about 10 seconds.]");

s = content("Our answer: the hard data may never count", "6. Question for you", "Carleigh");
const segs = [["easy third", C.accent4], ["medium third", C.accent3], ["hard third", C.accent2]];
segs.forEach(([t, col], i) => {
  s.addShape(pres.shapes.RECTANGLE, { x: 0.8 + i * 2.8, y: 2.0, w: 2.8, h: 0.6, fill: { color: col }, line: { color: "FFFFFF", width: 2 }, objectName: "Segment " + t });
  s.addText(t, { x: 0.8 + i * 2.8, y: 2.0, w: 2.8, h: 0.6, fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle", isTextBox: true, margin: 0 });
});
s.addText("one epoch of a forward curriculum →", { x: 0.8, y: 1.55, w: 8.4, h: 0.35, fontSize: 12, color: "6B6860", italic: true, isTextBox: true, margin: 0 });
s.addShape(pres.shapes.DOWN_ARROW, { x: 6.0, y: 1.25, w: 0.35, h: 0.7, fill: { color: C.text1 }, line: { color: C.text1 }, objectName: "Checkpoint marker" });
s.addText("lowest val. loss?", { x: 6.4, y: 1.15, w: 2.0, h: 0.35, fontSize: 12, bold: true, color: C.text1, isTextBox: true, margin: 0 });
s.addText([
  { text: "Loss can rise when the hardest problems arrive, so the lowest-loss checkpoint may come before the model learns from them.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "So the comparison isn't purely about order. Reverse ends on easy data and avoids this, which may help explain why reverse looks better on hard benchmarks.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Fix: ", options: { bold: true, color: C.text2 } },
  { text: "also report the final checkpoint, or select by accuracy on held-out problems from every tier.", options: {} },
], { x: 0.8, y: 2.95, w: 8.4, h: 2.1, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
s.addNotes("CARLEIGH: Here's our answer. In a forward curriculum, the hardest problems come at the end of each epoch. When the model starts training on them, its loss can go up for a while. If the lowest validation loss happens before that point, the checkpoint they report may never have learned much from its hardest examples. So the comparison isn't purely about order; it's also about how much of the data each run effectively used. A reverse curriculum ends on easy data, so it doesn't have this problem the same way. The fix would be to also report the final checkpoint, or choose checkpoints using accuracy on held-out problems from each tier.");

// Closing
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "6. Question for you" });
s.addText("Order is a real signal, but there's no universal best order", { placeholder: "title" });
s.addText([
  { text: "It depends on the model, the task, and how you define difficulty.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Code, Lab, and references: github.com/louisashowers/curriculum-learning-explained", options: { fontSize: 13, breakLine: true, hyperlink: { url: "https://github.com/louisashowers/curriculum-learning-explained" } } },
  { text: "Jia et al. 2026 · Bengio et al. 2009 · Soviany et al. 2022 · Hu et al. 2021 · Yu et al. 2023 · Wang et al. 2025", options: { fontSize: 11, color: "B8CFCB" } },
], { placeholder: "body" });
s.addNotes("LOUISA: So the takeaway: the order of training data is a real learning signal, but there's no universal best order. It depends on the model, the task, and how you define difficulty. CARLEIGH: Our code, the Curriculum Lab, and all our references are in the GitHub repo linked below. Thanks for watching!");

(async () => {
  const out = path.join(__dirname, "curriculum_presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
