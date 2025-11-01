# Robustness Evaluation of a Three-Class Detector-Aware MLP Under Surrogate-Driven Adversarial Perturbations

## 1. Problem setting and notation

We study robustness of a **three-class** tabular classifier (f_\theta:\mathbb{R}^d!\to!{0,1,2}) trained to predict

* (0): benign,
* (1): malicious,
* (2): adversarial (ADV).

The model is a residual MLP with softmax head (details in §3). Evaluation is performed with and without an **external adversarial-detector** (g:\mathbb{R}^{d_g}!\to![0,1]) (LightGBM), which outputs a probability-like score (s(x)=\Pr[\text{ADV}\mid x]). Decisions use a threshold (\tau): flag as adversarial if (s(x)\ge \tau).

Two closely related evaluation regimes are implemented:

* **Regime A (3-class corpus available).** A labeled 3-class dataset (\mathcal{D}*3={(x_i,y_i)}*{i=1}^N), (y\in{0,1,2}), is available. A *binary* surrogate is trained on a **separate** binary dataset (\mathcal{D}_2) and is used only to craft perturbations for a chosen subset of ground-truth labels (\mathcal{A}\subseteq{0,1}). All indices with (y\in\mathcal{A}) are perturbed; rows with (y=2) remain unchanged.

* **Regime B (binary corpus as base).** A binary dataset (\mathcal{D}*2!=!{(x_i,y_i)}) with (y!\in!{0,1}) is split into surrogate-train and evaluation-test. The 3-class model is evaluated on the test portion before/after attack. This regime probes how often (f*\theta) predicts class (2) on crafted adversarials (“fires ADV”), and how often adversarials slip through as ({0,1}).

In both regimes, attacks are crafted **in standardized feature space** (z=S(x)) using a *linear logistic regression* surrogate. Let (z=\mathrm{diag}(\sigma)^{-1}(x-\mu)) denote the StandardScaler transform fitted on the target model’s **training** set. All constraints and projections are imposed in (z)-space.

---

## 2. Threat model and attack set

* **Attacker knowledge.** White-box access to a **surrogate** logistic model (\hat{h}(z)=\sigma(w^\top z+b)) trained on a binary task; **no** gradients of the target (f_\theta) are used. This is a **transfer** attack against (f_\theta).
* **Perturbation set.** (L_\infty) ball in (z)-space with radius (\varepsilon), **plus** a box constraint to the observed training range (z\in[\underline{z},\overline{z}]) (per-feature mins/maxes from the target model’s training split). The feasible set is
  [
  \mathcal{B}_\infty(z_0,\varepsilon)\cap[\underline{z},\overline{z}],.
  ]
* **Attack objective.** For label (y\in{0,1}), maximize the surrogate logistic loss
  [
  \ell(z,y)=-\big[y\log \sigma(w^\top z{+}b) + (1{-}y)\log \big(1{-}\sigma(w^\top z{+}b)\big)\big].
  ]
  Its gradient w.r.t. (z) is
  [
  \nabla_z \ell(z,y) = (\sigma(w^\top z{+}b)-y), w,.
  ]

**FGSM/IFGSM/PGD in (z)-space.** Denote (p=\sigma(w^\top z+b)) and (r=\mathrm{sign}(p-y)\cdot \mathrm{sign}(w)) (the code uses the **sign of the exact gradient**). Starting at (z^{(0)}=z_0),
[
\boxed{;z^{(t+1)} \leftarrow \Pi_{\mathcal{B}_\infty(z_0,\varepsilon)\cap[\underline{z},\overline{z}]}\Big(z^{(t)} + \alpha, r^{(t)}\Big),;}
]
with step size (\alpha). Specializations:

* **FGSM:** (T{=}1,\ \alpha{=}\varepsilon).
* **IFGSM:** (T{>}1,\ \alpha=\varepsilon/T).
* **PGD:** (T{>}1,\ \alpha) user-set.

Projection (\Pi) clamps per-feature to both the (\varepsilon)-box about (z_0) and the global ([\underline{z},\overline{z}]) box.

---

## 3. Target model (f_\theta): residual MLP

Let the standardized input be (z\in\mathbb{R}^d). The MLP backbone stacks residual blocks
[
\text{RB}(h):\quad z\mapsto \phi!\Big(\mathrm{BN}\big(W_2,(\mathrm{Dropout},\phi(\mathrm{BN}(W_1 z)))\big)+P z\Big),
]
where (P) is identity or a learned projection to match dimensions, (\phi) is ReLU/GELU/SiLU, and BN is optional. The classifier is (f_\theta(z)=\mathrm{softmax}(W_\mathrm{head},h(z))\in\Delta^2). Predictions are (\hat{y}=\arg\max_c f_\theta(z)_c).

---

## 4. Detector (g) and decision policies

The detector ingests raw (de-standardized) features and outputs (s(x)\in[0,1]) interpreted as (\Pr[\text{ADV}\mid x]). Given a threshold (\tau),

* **Detector decision:** (\hat{a}_g(x)=\mathbb{I}{s(x)\ge\tau}).
* **Model “ADV” decision:** (\hat{a}_f(x)=\mathbb{I}{\hat{y}(x)=2}).
* **Union rule (logical OR):** (\hat{a}_\cup(x)=\mathbb{I}{\hat{a}_g(x)=1\ \lor\ \hat{a}_f(x)=1}).

Thresholds are obtained by sweeping the empirical ROC using **clean** scores (S_\text{nat}={s(x):y\in{0,1}}) and **adversarial** scores (S_\text{adv}={s(x^\star):y\in{0,1}}). For any (\tau),
[
\mathrm{FPR}(\tau)=\Pr_{x\sim\text{nat}}\big[s(x)\ge \tau\big],\qquad
\mathrm{TPR}(\tau)=\Pr_{x^\star\sim\text{adv}}\big[s(x^\star)\ge \tau\big],\quad
\mathrm{FNR}(\tau)=1-\mathrm{TPR}(\tau).
]

Implemented selector policies (the code supports **all**) are:

* **FPR budget:** choose (\tau) with minimal FPR subject to (\mathrm{FPR}(\tau)\le B); among feasible, maximize TPR.
* **Min-cost:** minimize (C(\tau)=c_\mathrm{FP},\mathrm{FPR}(\tau)+c_\mathrm{FN},\mathrm{FNR}(\tau)).
* **Max Youden (J):** (J(\tau)=\mathrm{TPR}(\tau)+\big(1-\mathrm{FPR}(\tau)\big)-1).
* **EER:** (\tau) minimizing (|\mathrm{FPR}(\tau)-\mathrm{FNR}(\tau)|).
* **Fixed FPR targets:** report (\tau) at (\mathrm{FPR}\in{1%,5%}).

The sweep is implemented via **sorted unique score grid** (or quantiles), using vectorized search over thresholds.

---

## 5. Evaluation protocol

### 5.1 Data alignment and standardization

* Fit StandardScaler ((\mu,\sigma)) and determine ([\underline{z},\overline{z}]) on the **target model’s train split**.
* All attacks are crafted in (z)-space; detector features are evaluated in **raw** space via inverse transform.

### 5.2 Metrics (multi-class and detector-aware)

For predictions (\hat{y}) and truths (y):

* **Macro** ( \text{Precision},\ \text{Recall},\ \text{F1}), **Accuracy**, **Balanced Accuracy**.
* **Confusion** (C\in\mathbb{N}^{3\times 3}) with labels ([0,1,2]) and (\mathrm{acc}=\frac{\mathrm{tr}(C)}{\sum C}).
* **False-ADV rate on clean:** (\Pr[\hat{y}=2\mid \text{clean}]).
* **ADV detection rate by model alone:** (\Pr[\hat{y}=2\mid \text{adv}]).
* **Slip-through rate:** (\Pr[\hat{y}\in{0,1}\mid \text{adv}]).
* **Detector coverage:** on any set (\mathcal{S}), (\text{cov}(\tau)=\Pr[s(x)<\tau,|,x\in\mathcal{S}]) (accepted fraction).
* **Union detection performance:** (\mathrm{FPR}*\cup(\tau)=\Pr[\hat{a}*\cup=1\mid \text{clean}]), (\mathrm{TPR}*\cup(\tau)=\Pr[\hat{a}*\cup=1\mid \text{adv}]).
* **Downstream accuracy on accepted sets:** accuracy of (f_\theta) on subsets ({x: s(x)<\tau}) for clean and adversarial.

All reported values are computed either on the **full test set** (Regime B) or on the 3-class test set with NAT subset treated separately for detector analysis (Regime A).

---

## 6. Algorithms

### 6.1 Surrogate training (binary, in (z)-space)

**Input:** binary dataset (\mathcal{D}_2), scaler (S), feature order; optional sample cap.
**Output:** logistic surrogate ((w,b)).

1. Align columns to the 3-class feature order, coerce numerics, fill NaNs with (0).
2. Transform (z=S(x)); optionally subsample for speed.
3. Fit (w,b) by logistic regression (LBFGS), (\max)  iterations per config.

### 6.2 FGSM / IFGSM / PGD (in (z)-space)

**Input:** surrogate ((w,b)), clean (z_0), label (y\in{0,1}), (\varepsilon,\alpha,T,[\underline{z},\overline{z}]).
**Output:** (z^\star).

1. Initialize (z^{(0)}\leftarrow z_0).
2. For (t=0,\dots,T{-}1):

   * (p^{(t)}\leftarrow \sigma(w^\top z^{(t)}+b)).
   * (r^{(t)}\leftarrow \mathrm{sign}(p^{(t)}{-}y)\cdot \mathrm{sign}(w)).
   * (z^{(t+1)}\leftarrow \Pi_{\mathcal{B}_\infty(z_0,\varepsilon)\cap[\underline{z},\overline{z}]}\big(z^{(t)}+\alpha r^{(t)}\big)).
3. Return (z^\star=z^{(T)}).

**Special cases.** FGSM uses (T{=}1,\ \alpha{=}\varepsilon). IFGSM uses (T{>}1,\ \alpha{=}\varepsilon/T).

### 6.3 Detector threshold selection

**Input:** clean scores (S_\text{nat}), adversarial scores (S_\text{adv}), policy config.
**Output:** (\tau^\star) and reference thresholds.

1. Build grid (\mathcal{T}) over unique (or quantile) scores.
2. For each (\tau\in\mathcal{T}), compute (\mathrm{FPR}(\tau),\ \mathrm{TPR}(\tau),\ \mathrm{FNR}(\tau)).
3. Apply selection rule:

   * **FPR budget (B):** pick (\tau) with (\mathrm{FPR}\le B) and maximal TPR; fallback to min-FPR.
   * **Min-cost:** minimize (c_\mathrm{FP}\mathrm{FPR}+c_\mathrm{FN}\mathrm{FNR}).
   * **Max (J),** **EER** as defined in §4.

### 6.4 Detector-aware evaluation

Given (\tau), compute for clean and adversarial sets:

* Detector alone: (\mathrm{FPR}(\tau), \mathrm{TPR}(\tau)).
* Model alone: false-ADV (clean), ADV-detect (adv).
* **Union rule:** (\mathrm{FPR}*\cup(\tau), \mathrm{TPR}*\cup(\tau)).
* On **accepted** subsets ({x:s(x)<\tau}), report accuracy/confusion of (f_\theta).

---

## 7. Implementation details reflected in the code

* **Exact gradient sign for logistic loss.** The update uses (\mathrm{sign}((\sigma(w^\top z+b)-y),w)), which is the sign of (\nabla_z \ell).
* **Two boxes for projection.** Per-update clamping to the (\varepsilon)-ball around (z_0) and to the empirical train bounds ([\underline{z},\overline{z}]) prevents out-of-distribution drift in standardized coordinates.
* **Chunked inference.** All large-N computations (MLP softmax, detector scoring) run in fixed-size chunks to keep memory bounded.
* **Column alignment & numeric coercion.** Inputs are rebuilt in the exact feature order used by training, coercing to numeric with NaN→0 to avoid schema drift.
* **Regime-specific handling.**
  – *Regime A* perturbs only rows with labels in a configured **attack-class subset** (\mathcal{A}\subseteq{0,1}); class-2 rows are copied through.
  – *Regime B* trains the surrogate on a split of the binary corpus and evaluates on the disjoint test split; all test rows are attackable.

---

## 8. Reporting

For each attack family (A\in{\text{FGSM},\text{IFGSM},\text{PGD}}), the pipeline emits two JSON artifacts:

* **without_detector/(A).json**
  Clean multi-class metrics and confusion; adversarial multi-class metrics and confusion; model’s ADV firing rate; slip-through rate; attack hyperparameters.

* **with_detector/(A).json**
  Detector thresholds ((\tau_{J}), (\tau_{\text{EER}}), (\tau_{\text{FPR}@1%}), (\tau_{\text{FPR}@5%}), and **policy** (\tau^\star)); detector-alone FPR/TPR; model-alone ADV firing and false-ADV; **union** FPR/TPR; optional downstream accuracy on **accepted** subsets; and (Regime A) acceptance coverage, counts, and optional accepted-index dumps.

These artifacts are flat, reproducible, and suitable for tables and plots (e.g., trade-offs vs (\tau), ADV-as-NAT slip, coverage vs accuracy).

---

## 9. Mathematical summary (at a glance)

* **Standardization:** (z=S(x)=\mathrm{diag}(\sigma)^{-1}(x-\mu)).
* **Surrogate loss:** (\ell(z,y)=-y\log p-(1-y)\log(1-p),\quad p=\sigma(w^\top z+b)).
* **Gradient:** (\nabla_z \ell(z,y)=(p-y)w).
* **PGD update:** (z^{t+1}=\Pi_{ \mathcal{B}_\infty(z_0,\varepsilon)\cap[\underline{z},\overline{z}]}!\big(z^t+\alpha,\mathrm{sign}(\nabla_z \ell(z^t,y))\big)).
* **Detector ROC:** (\mathrm{FPR}(\tau)=\Pr[s(x)\ge\tau\mid\text{nat}],\quad \mathrm{TPR}(\tau)=\Pr[s(x^\star)\ge\tau\mid\text{adv}]).
* **Youden:** (J(\tau)=\mathrm{TPR}(\tau)+1-\mathrm{FPR}(\tau)-1).
* **EER:** (\tau^\text{EER}=\arg\min_\tau |\mathrm{FPR}(\tau)-\mathrm{FNR}(\tau)|).
* **Cost-optimal (\tau):** (\tau^\star=\arg\min_\tau c_\mathrm{FP}\mathrm{FPR}(\tau)+c_\mathrm{FN}\mathrm{FNR}(\tau)).
* **Union rule:** (\hat{a}*\cup(x)=\mathbb{I}{s(x)\ge\tau\ \lor\ \arg\max f*\theta(S(x))=2}).

---

## 10. What to emphasize in a Q1-level paper built from this

* **Transfer-attack framing:** clean separation of surrogate gradients from the target network; arguments for **gradient-direction sufficiency** under logistic loss on standardized features.
* **Constraint realism:** two-box projection in a standardized coordinate system is defensible and reproducible; discuss its effect on attack strength vs plausibility.
* **Detector-model composition:** analyze **union** vs **detector-only** and **model-only** curves; quantify how detector gating changes downstream accuracy and coverage.
* **Threshold policy as objective control:** show that different operational constraints (FPR budgets, asymmetric costs) yield different (\tau^\star) and thus different union trade-offs.
* **Failure modes:** report **false-ADV on clean** and **ADV-as-NAT slip** explicitly; stratify by true class (y\in{0,1}).
* **Ablations:** vary (\varepsilon), steps (T), and (\alpha); compare IFGSM vs PGD; evaluate sensitivity to ([\underline{z},\overline{z}]) bounds and to the surrogate’s sample cap.

---

## 11. Reproducibility notes from the implementation

* Feature order and scaler are loaded from the trained model’s `_global` artifacts; all inputs are coerced to this schema.
* All large-N operations are chunked (default 200k) to stabilize memory usage across hardware.
* JSON outputs include timestamps, all attack hyperparameters, and the exact selector policy configuration used to pick (\tau).

---

## 12. Minimal pseudocode (end-to-end)

```
Input: trained fθ with scaler S and bounds [zmin,zmax], detector g, datasets D3 or D2
for each regime in {A,B}:
  prepare evaluation split (align columns, numeric, standardize with S)
  train surrogate logistic (w,b) on z-space binary data (split or external)
  for attack ∈ {FGSM, IFGSM, PGD} with (ε, α, T):
    craft z_adv by iterative sign(∇z ℓ) with projection to B∞(z0,ε) ∩ [zmin,zmax]
    evaluate model: ŷ_clean = argmax fθ(z), ŷ_adv = argmax fθ(z_adv)
    compute multiclass metrics & confusion on clean and adv
    if detector available:
      x_clean = S^{-1}(z), x_adv = S^{-1}(z_adv)
      scores_nat = g(x_clean), scores_adv = g(x_adv)
      compute τ via ROC sweep (policies: FPR budget, min-cost, maxJ, EER, etc.)
      for each τ: report detector FPR/TPR, union FPR/TPR, coverage, and downstream accuracy on accepted sets
    write flat JSON artifacts under results_defence_base3/{without_detector,with_detector}/
```

---

### (Reference only) Quick mapping: outputs ⇄ script variants

* **Regime A script** — *“3-class robustness eval with attack-class subset and detector coverage”*
  Filename header: `attack_evuluate_base3.py` (first block).
  Key configs: `dataset_3c`, `dataset_surrogate`, `attack_classes`, `dump_indices`.
  Outputs:

  * `results_defence_base3/without_detector/{FGSM,IFGSM,PGD}.json`
  * `results_defence_base3/with_detector/{FGSM,IFGSM,PGD}.json`
    Includes `nat_rows_for_detector`, per-op `coverage_*`, `counts`, optional `accepted_indices__*.json`.

* **Regime B script** — *“2-class attack eval on 3-class model with τ-policy (fpr_budget/min_cost/etc.)”*
  Filename header: `attack_evuluate_base3.py` (second block).
  Key configs: `dataset_bin`, `surrogate_train_size`, `detector_tau.policy`.
  Outputs:

  * `results_defence_base3/without_detector/{FGSM,IFGSM,PGD}.json`
  * `results_defence_base3/with_detector/{FGSM,IFGSM,PGD}.json`
    Includes `thresholds.tau_policy`, `ops._policy_eval`, and `combined_union` (union FPR/TPR).

# A Formal Description of the Adversarial-Detector Pipeline

## 1. System Overview

The script implements a two-phase pipeline for building an **adversarial-example detector** on tabular URL-lexical features:

* **Phase A (Dataset Synthesis):** Standardize features, craft adversarial variants in standardized space (z), invert to raw feature space (x), enforce feature-domain constraints, and stream a *balanced* detector dataset to CSV with labels (\texttt{is_adv}\in{0,1}) and provenance metadata ((\texttt{parent_idx}), (\texttt{attack_type}), (\texttt{source_model})).
* **Phase B (Detector Selection):** Split by *parent groups* to prevent leakage, train a small set of candidate detectors (LightGBM, optional XGBoost, Logistic Regression), and select the winner by validation AUROC (ties broken by average precision, then F1). Rich metrics (including ECE) and plots are emitted.

The detector’s positive class is **“adversarial”** ((\texttt{is_adv}=1)). All attack crafting happens in the standardized feature space using either the true teacher model (when available and Torch-based), linear closed-form gradients for linear models, or a distilled **surrogate MLP** for black-box teachers (e.g., tree ensembles).

---

## 2. Notation and Preliminaries

Let the original dataset be
[
\mathcal{D}={(x_i,y_i)}*{i=1}^{N},\quad y_i\in{0,1},
]
with numeric feature vector (x_i\in\mathbb{R}^d). A train-only **StandardScaler** with mean (\mu\in\mathbb{R}^d) and std (\sigma\in\mathbb{R}^d) defines the standardized map
[
z = S(x) ;=; (x-\mu)\oslash \sigma, \qquad x = S^{-1}(z) ;=; \mu + \sigma \odot z,
]
applied feature-wise. In standardized space we maintain box constraints (z*{\min}\le z \le z_{\max}) estimated from the full dataset.

A **teacher** model (f) yields either logits (f(z)\in\mathbb{R}) (binary) or calibrated probabilities (\sigma(f(z))\in[0,1]), where (\sigma(u)=1/(1+e^{-u})). When a non-differentiable teacher is used (e.g., LightGBM), the pipeline trains a differentiable **surrogate** (g_\theta(z)) and attacks (g_\theta) instead (black-box by distillation).

For detector training, the **group identifier** for each example is the original row index (\texttt{parent_idx}). Group-wise splitting ensures that all derived examples from the same parent (natural + adversarial variants) reside within the same split, preventing leakage.

---

## 3. Threat Model and Attack Space

### 3.1 White-box (Torch Teachers)

If the teacher is a Torch model, the pipeline uses exact gradients (\nabla_z \mathcal{L}) of the binary cross-entropy
[
\mathcal{L}(z, y) ;=; \text{BCEWithLogits}\big(f(z),,y\big).
]

### 3.2 Linear White-box (LogReg / Calibrated Linear SVM)

For linear teachers with (f(z)=w^\top z + b),

* **Logistic loss:** (\mathcal{L}*{\text{log}}(z,y) = \log!\big(1+\exp(-y' f(z))\big)), with (y'\in{-1,+1}), gradient (\nabla_z \mathcal{L}*{\text{log}} = -y' \sigma(-y' f(z)), w).
* **Hinge loss:** (\mathcal{L}*{\text{hinge}}(z,y) = \max{0,1 - y'f(z)}), subgradient (\nabla_z \mathcal{L}*{\text{hinge}} = \begin{cases}-y' w & \text{if } y'f(z)<1\ 0 & \text{else.}\end{cases})

### 3.3 Black-box (Trees, etc.)

Train a surrogate (g_\theta) by:

1. **Base fit** on ((z,y)) via BCE with class weighting,
2. **Distillation** toward the teacher’s soft targets (s = p_T(y{=}1\mid z)) (when available) by minimizing
   [
   \min_\theta ;\frac{1}{n}\sum_{i=1}^n \text{BCE}\big(\sigma(g_\theta(z_i)),, s_i\big).
   ]

### 3.4 Attack Objectives in (z)-space

* **FGSM (single-step PGD):**
  [
  z^{\text{adv}} ;=; \Pi_{\mathcal{B}*\infty(z,\varepsilon)\cap [z*{\min},z_{\max}]}!\Big(z ;+; \varepsilon, \mathrm{sign}\big(\nabla_z \mathcal{L}(z,y)\big)\Big).
  ]

* **PGD (multi-step, restarts (R)):**
  [
  z^{(t+1)} ;=; \Pi_{\mathcal{B}*\infty(z,\varepsilon)\cap [z*{\min},z_{\max}]}!\Big(z^{(t)} ;+; \alpha, \mathrm{sign}\big(\nabla_z \mathcal{L}(z^{(t)},y)\big)\Big),
  ]
  with optional random start (z^{(0)}= z + \mathcal{U}[-\varepsilon,+\varepsilon]) and selection of the restart producing maximum loss.

* **Carlini–Wagner (L_2) (CW-L2):** Optimize a perturbation (\delta) by SGD on
  [
  \min_\delta ;|\delta|*2^2 ;+; c \cdot \max\big(0,, \kappa - y' f(z+\delta) \big),
  ]
  with periodic projection to the box ([z*{\min},z_{\max}]) and optional (L_2) clipping (|\delta|_2\le \tau).

* **Noise baselines:** (controls)
  [
  \text{Uniform } ; z^{\text{adv}} = z + U[-\varepsilon,\varepsilon],\quad
  \text{Gaussian } ; z^{\text{adv}} = z + \mathcal{N}(0,\sigma^2 I),\quad
  \text{Dropout } ; z^{\text{adv}} = z \odot \mathbf{m} + \xi,
  ]
  with (\mathbf{m}\sim\mathrm{Bernoulli}(1-p)) and small jitter (\xi).

All crafted (z^{\text{adv}}) are mapped back to raw feature space (x^{\text{adv}}=S^{-1}(z^{\text{adv}})) and passed through **domain enforcement** (next section).

---

## 4. Feature-Domain Enforcement

Let (\mathcal{C}*{\text{ratio}}, \mathcal{C}*{\text{nonneg}}, \mathcal{C}*{\text{int}}, \mathcal{C}*{\text{bin}}) be feature index sets inferred by heuristics:

* **Ratios:** (x_j \leftarrow \mathrm{clip}(x_j,0,1)).
* **Non-negative:** (x_j \leftarrow \max(x_j,0)).
* **Int-like counts:** (x_j \leftarrow \mathrm{round}(x_j)).
* **Binary flags:** (x_j \leftarrow \mathbb{1}[x_j \ge 0.5]).

Define the projection (\Pi_{\text{dom}}:\mathbb{R}^d\to\mathcal{X}) by applying the above operators to form a valid **feature manifold** (\mathcal{X}\subseteq \mathbb{R}^d). Final adversarial examples are
[
\tilde{x}^{\text{adv}} ;=; \Pi_{\text{dom}}!\big(S^{-1}(z^{\text{adv}})\big).
]

---

## 5. Balanced Dataset Synthesis (Phase A)

### 5.1 Budgeting and Caps

Let (\mathcal{N}) be the set of natural examples written to the defense CSV (optionally down-sampled). The **adversarial budget** is
[
B ;=; \left\lfloor \rho, |\mathcal{N}| \right\rfloor,
]
with (\rho=) (\texttt{target_adv_to_nat_ratio}). For a set of available source models (\mathcal{M}),
[
B_m ;=; \left\lfloor \frac{B}{|\mathcal{M}|} \right\rfloor,\quad \sum_{m\in\mathcal{M}} B_m \le B,
]
with remainders distributed deterministically. Per-attack allocations (B_{m,r}) are uniform over the selected attack recipes for model (m) (optionally disabled).

A **per-parent cap** (\kappa=\texttt{max_adv_per_parent}) ensures diversity:
[
\forall,i:\quad #{\text{ADV derived from parent }i} ;\le; \kappa.
]

### 5.2 Parent Selection and Determinism

Parents are sampled from the **test split** by default (or the full dataset if requested). For each pair ((m,r)) a deterministic permutation (\pi_{m,r}) of parents is computed from a salted hash; rows are picked in order while honoring (\kappa) until (B_{m,r}) examples are written.

### 5.3 Streaming Write Contract

Rows are **stream-appended** to avoid memory blow-ups. The defense CSV columns are:

* numeric features (ordered as in the saved schema),
* `orig_label` (original (y)),
* `is_adv` (\in{0,1}),
* `attack_type` (e.g., `PGD_eps0.4_a0.05_s20_r2`),
* `source_model` (teacher identifier),
* `parent_idx` (original row index).

---

## 6. Group-wise Splitting and Detector Training (Phase B)

### 6.1 Group-wise Stratified Split

Define group (g_i=\texttt{parent_idx}_i) and detector label (t_i=\texttt{is_adv}_i).
Let (\mathcal{G}^+={g: \exists i,; g_i=g,; t_i=1}) and (\mathcal{G}^-={g: \forall i,; g_i=g\Rightarrow t_i=0}).
We randomly partition (\mathcal{G}^+) and (\mathcal{G}^-) into train/val/test with ratios (\alpha,\beta,\gamma) (defaults (0.7/0.1/0.2)), and **materialize indices** by membership. We retry up to 32 times to ensure each split contains both classes.

### 6.2 Candidate Models and Training

* **LightGBM:** objective=`binary`, metrics=`auc`,`binary_logloss`, class weight via `scale_pos_weight = \frac{\#\text{neg}}{\#\text{pos}}`, early stopping, GPU if available with deterministic seeds.
* **XGBoost (optional):** `binary:logistic` with `hist` or `gpu_hist`, early stopping.
* **Logistic Regression:** `saga`, (L_2), class_weight=`balanced`.

### 6.3 Selection Criterion and Reporting

Let (s_i) denote the candidate’s score for example (i) (probability when available; otherwise margin). On the validation split:

* **Primary:** maximize AUROC;
* **Tie-breakers:** maximize Average Precision (area under PR curve), then F1 at 0.5.

The selected model is then evaluated on **validation** and **test** with:

* Accuracy, Precision, Recall, F1, Balanced Accuracy,
* MCC (Matthews), Cohen’s (\kappa),
* Specificity (\frac{\text{TN}}{\text{TN}+\text{FP}}),
* AUROC and Average Precision,
* **Brier score** ( \frac{1}{n}\sum_i (p_i-t_i)^2 ) (if probabilistic),
* **Cross-entropy** (log loss),
* **ECE** (Expected Calibration Error) with (B) bins:
  [
  \mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}, \big| \mathrm{acc}(b) - \mathrm{conf}(b)\big|,
  ]
  where (n_b) is bin count, (\mathrm{acc}(b)) is empirical accuracy, and (\mathrm{conf}(b)) is mean predicted probability in bin (b).
  Plots include confusion matrices and ROC curves.

---

## 7. Surrogate Learning Objectives

### 7.1 Base Surrogate

Given training pairs ((z_i, y_i)), class imbalance is handled via a **positive class weight** (\lambda = \frac{N_{\text{neg}}}{N_{\text{pos}}}). The base loss is
[
\min_\theta ;\frac{1}{n}\sum_{i=1}^{n} \mathrm{BCE}\big(\sigma(g_\theta(z_i)),, y_i;,\text{pos_weight}=\lambda\big).
]

### 7.2 Distillation Toward Teacher

When the teacher exposes soft targets (s_i\in[0,1]),
[
\min_\theta ;\frac{1}{n}\sum_{i=1}^{n} \mathrm{BCE}\big(\sigma(g_\theta(z_i)),, s_i\big).
]
This preserves the teacher’s decision geometry in (z), improving transferability of adversarial examples, especially for non-differentiable teachers.

---

## 8. Determinism and Reproducibility

* **Random seeds**: one global seed drives NumPy/Torch and hashing.
* **Per-(model, attack)** permutations**:** seeded via Blake2b on a canonical tag string.
* **Artifacts:** scaler, schema, global split, surrogate weights, and trained detector artifacts are persisted.
* **GPU fallbacks:** LGBM/XGB try GPU then fall back to CPU; attack code halves batch size on CUDA OOM and retries.

---

## 9. Computational Complexity (High-level)

Let (N) be total rows, (d) feature dimension, (P) parent count used for attacks, (R) number of attack recipes, (S) PGD steps, and (R_0) restarts.

* **Standardization & schema:** (O(Nd)).
* **Surrogate base + distillation:** each pass is (O(Nd)); epochs are small (default 6+6).
* **FGSM:** (O(Pd)) forward+backward once.
* **PGD:** (O(R_0 S P d)) forward+backward.
* **CW-L2:** similar to PGD with per-step SGD and box projection; practical (O(S P d)).
* **Streaming writes:** linear in rows written.
* **Detectors:** tree learners are roughly (O(T N' \log N')) with (T) trees over (N') defense rows; Logistic Regression is (O(I N' d)) with (I) solver iterations.

The script uses chunked prediction and streaming CSV to maintain (O(d)) memory overhead beyond data batches.

---

## 10. Failure Modes and Guardrails

* **Domain drift guard:** report (\max_j| \hat{\mu}_j |) and (\max_j| \hat{\sigma}_j - 1|) in standardized space.
* **Per-parent cap** prevents pathological duplication of a small subset of parents.
* **Group-wise split** avoids leakage and overly optimistic validation metrics.
* **Attack box constraints** ([z_{\min},z_{\max}]) plus (\Pi_{\text{dom}}) keep adversarials within plausible feature regimes.

---

## 11. Algorithmic Summaries

### Algorithm 1 — Phase A: Balanced Defense Dataset

1. **Load** ( \mathcal{D} ) and **build/reuse** ((\mu,\sigma)) and feature schema.
2. **Compute** (z=S(x)); estimate (z_{\min}, z_{\max}).
3. **Write NAT rows** (optionally capped) with metadata (\texttt{is_adv}=0).
4. **Budgeting:** (B=\lfloor \rho,|\mathcal{N}|\rfloor); split (B) across models and attacks; set per-parent cap (\kappa).
5. **Train surrogate base** on train split; **distill** if teacher is black-box.
6. For each ((m,r)) in attack list:

   * **Craft** (z^{\text{adv}}) per objective (FGSM/PGD/CW/noise).
   * **Invert** to (x^{\text{adv}}=S^{-1}(z^{\text{adv}})); **project** (\tilde{x}^{\text{adv}}=\Pi_{\text{dom}}(x^{\text{adv}})).
   * **Select parents** via deterministic permutation with per-parent cap; **append** rows with (\texttt{is_adv}=1).
7. **Emit** summary counts.

### Algorithm 2 — Phase B: Detector Selection

1. **Load** defense CSV (\Rightarrow (X,t,g)) where (t=\texttt{is_adv}), (g=\texttt{parent_idx}).
2. **Group-wise stratified split** of (g) into train/val/test ensuring both classes in each.
3. **Train candidates** (LightGBM, XGBoost*, Logistic Regression) with class balancing / early stopping.
4. **Select winner** by val AUROC (\rightarrow) tie-breakers AP, F1.
5. **Evaluate** on val & test with rich metrics, ECE, and plots.
6. **Persist** artifacts and write `best_model_info.json`.

(*XGBoost is optional based on availability.)

---

## 12. Practical Choices and Rationale

* **Work in standardized space** (stabilizes gradient scales across heterogeneous URL features).
* **Project back to raw & enforce domains** (prevents invalid counts/flags and ratio violations).
* **Group-wise splits** are essential because ADV rows are highly correlated with their NAT parents.
* **Small candidate set** (LGBM, LR, optional XGB) provides a good Pareto of capacity vs. interpretability; LightGBM often wins with tabular data and supports class imbalance naturally.
* **Calibration checks (ECE/Brier)** matter because the detector’s operating point (threshold (\tau)) will be tuned to penalize false alarms on NAT in downstream deployments.

---

## 13. Suggested Mathematical Appendix (for your paper)

* **FGSM/PGD box-constrained maximization**:
  [
  \max_{|z'-z|*\infty\le\varepsilon,; z*{\min}\le z'\le z_{\max}} \mathcal{L}(z',y),
  ]
  solved by (projected) gradient ascent with step (\alpha).
* **CW-L2 with margin (\kappa)** (binary):
  [
  \min_{\delta};|\delta|*2^2 + c,\max(0,\kappa - y'f(z+\delta)),\quad z*{\min}\le z+\delta\le z_{\max}.
  ]
* **ECE** as an integral approximation over confidence partitions; **Brier** as proper scoring rule; **MCC** and **(\kappa)** definitions for class-imbalance robustness.

---

## 14. Limitations and Extensions (concise)

* **Semantic validity:** domain projection enforces basic numeric constraints but not *causal* feature dependencies (future work: structured projection via integer programs or learned denoisers).
* **Attack coverage:** current recipes cover (\ell_\infty)/(L_2) and noise controls; extending to **decision-based** or **distribution-shift** perturbations would broaden robustness.
* **Labeling:** (\texttt{is_adv}) is synthetically defined; augmenting with *real-world* hard negatives (e.g., rare but benign edge-cases) improves detector specificity.

---

### Where to tighten the paper

In a Q1 manuscript, emphasize: (i) group-wise split justification and leakage analysis, (ii) ablations over (\rho), (\kappa), attack mixtures, and (iii) calibration-aware thresholding to minimize NAT false positives at fixed ADV detection rates. A small theoretical note showing that standardized-space PGD with domain projection is equivalent to raw-space PGD under an affine change of variables (plus projection) can also be included.

---

## (Separate) Quick Reference — Outputs ↔ Script

* **Script:** `make_and_train_adv_detector.py`
  **Emits (Phase A):**

  * `models/_global/` → `scaler.joblib`, `feature_columns.json`, `split_indices.json`, `preprocessing_drift.json`, `surrogate_base.pt`
  * `features_adversarial_defense_dataset.csv` (balanced NAT+ADV with provenance)
* **Emits (Phase B):**

  * `models/Defense-LGBM/` → `model.joblib`, `model.txt`, `defense_split_indices.json`, `feature_columns.json`, `best_model_info.json`
  * `results_defense_features/Defense-LGBM/` →
    `candidate_summary.json`, `params_used.json`, `metrics_val.json`, `metrics_test.json`,
    `classification_report_val.txt`, `classification_report_test.txt`,
    `confusion_matrix_val.png`, `confusion_matrix_test.png`, `roc_curve_val.png`, `roc_curve_test.png`


# Methods & Formulations for Residual-MLP Training and ℓ∞ Adversarial Evaluation (Tabular, Binary)

## 1. Problem setting and notation

Let a dataset (\mathcal{D}={(\mathbf{x}*i,y_i)}*{i=1}^N) with (y_i\in{0,1}) and (\mathbf{x}*i\in\mathbb{R}^F). The training pipeline estimates a binary classifier (f*\theta:\mathbb{R}^F\to[0,1]) implemented as a residual multi-layer perceptron (MLP). Feature standardization is fit on the training split only and applied to all splits. Adversarial evaluation perturbs **standardized** features under an ℓ∞ budget (\varepsilon), with optional box constraints in standardized space.

We denote the train/val/test disjoint index sets by (\mathcal{I}*{\text{tr}},\mathcal{I}*{\text{val}},\mathcal{I}_{\text{te}}) (70/10/20 stratified split).

---

## 2. Data preprocessing and diagnostics

### 2.1 Standardization (train-only)

A `StandardScaler` computes per-feature mean (\mu_j) and standard deviation (\sigma_j) on (\mathcal{I}*{\text{tr}}). Standardized inputs:
[
\tilde{x}*{i,j} = \frac{x_{i,j}-\mu_j}{\sigma_j}, \quad j=1,\dots,F.
]
All learning and attacks operate on (\tilde{\mathbf{x}}).

### 2.2 Outlier scan and drift analysis

* **Isolation Forest** (fit on (\tilde{\mathbf{X}}_{\text{tr}})) reports flagged fractions across splits for a configured contamination rate.
* **Dataset shift** is summarized on raw (pre-scaled) train vs. test via:

  * **KS statistic** per feature (j): (\mathrm{KS}*j = \sup*{v} |F_{j,\text{tr}}(v)-F_{j,\text{te}}(v)|).
  * **Population Stability Index (PSI)** with train-quantile bins ({B_b}*{b=1}^B):
    [
    \mathrm{PSI}*j = \sum*{b=1}^B (q*{b}-p_{b})\log!\frac{q_{b}}{p_{b}},\quad
    p_b = \Pr_{\text{tr}}(x_j\in B_b),;; q_b=\Pr_{\text{te}}(x_j\in B_b).
    ]

---

## 3. Model architecture (Residual MLP)

### 3.1 Residual block

Each block maps (\mathbf{h}\in\mathbb{R}^{d_{\text{in}}}) to (\mathbb{R}^{d_{\text{out}}}) with two affine layers, optional batch normalization, nonlinearities, and dropout; a projection aligns dimensions for the skip path:
[
\begin{aligned}
\mathbf{z}_1 &= \phi!\big(\mathrm{BN}_1(W_1\mathbf{h} + \mathbf{b}_1)\big), \
\mathbf{z}_2 &= \mathrm{BN}_2(W_2\mathbf{z}_1 + \mathbf{b}*2), \
\mathbf{h}' &= \phi!\big(\mathbf{z}*2 + P\mathbf{h}\big), \qquad
P=\begin{cases}I, & d*{\text{in}}=d*{\text{out}}\ W_P, & \text{otherwise}\end{cases}
\end{aligned}
]
where (\phi\in{\mathrm{ReLU},\mathrm{GELU},\mathrm{SiLU}}); dropout is applied after activations. Blocks are stacked with hidden widths ((H_1,\dots,H_L)). The head is linear: (s(\mathbf{x}) = \mathbf{w}^\top \mathbf{h}*L + b), with probability (p*\theta(\mathbf{x})=\sigma(s(\mathbf{x}))).

This residual design improves gradient flow and enables deeper tabular nets without sacrificing optimization stability.

---

## 4. Training objective, optimization, and calibration metrics

### 4.1 Loss with class imbalance reweighting

The trainer uses `BCEWithLogitsLoss` with positive-class reweighting:
[
\mathcal{L}(\theta) = -\frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}}
\Big[
\texttt{pos_weight}\cdot y_i\log\sigma(s_i)

* (1-y_i)\log\big(1-\sigma(s_i)\big)
  \Big],
  ]
  where (s_i) is the logit for sample (i), (\sigma(\cdot)) is the logistic sigmoid, and (\texttt{pos_weight}=\frac{N_{\text{neg}}}{N_{\text{pos}}}) computed on the training split.

### 4.2 Optimization and learning-rate scheduling

* Optimizer: AdamW (default) or Adam; mixed precision (AMP) is enabled on CUDA.
* Schedulers: cosine, step decay, or Reduce-On-Plateau (monitors validation AUC).
* Early stopping on validation AUC with a minimum improvement (\delta) and patience (P).

### 4.3 Model selection and thresholding

Primary model selection uses validation AUC. For deployment-style reporting, a threshold (\tau^\star) is chosen on the validation split (maximizing F1 by default; Youden’s (J=\mathrm{TPR}+\mathrm{TNR}-1) is also recorded), then applied to test probabilities.

### 4.4 Evaluation metrics and calibration

For a split with labels (\mathbf{y}) and scores (\mathbf{p}):

* Discrimination: Accuracy, Precision/Recall/F1, Balanced Accuracy, ROC-AUC, PR-AUC, MCC, Cohen’s (\kappa).
* Calibration: **Brier score** (\frac{1}{n}\sum_i (p_i-y_i)^2); **Cross-entropy** (-\frac{1}{n}\sum_i[y_i\log p_i + (1-y_i)\log(1-p_i)]).
* **Expected Calibration Error (ECE)** with (M) bins:
  [
  \mathrm{ECE}
  = \sum_{m=1}^M \frac{|B_m|}{n},\Big|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\Big|,
  \quad
  \mathrm{acc}(B_m)=\frac{1}{|B_m|}\sum_{i\in B_m}y_i,;;
  \mathrm{conf}(B_m)=\frac{1}{|B_m|}\sum_{i\in B_m}p_i.
  ]

### 4.5 Permutation feature importance (ΔAUC)

Baseline test AUC (A_0) is computed. For each feature (j), values are randomly permuted (repeat (R) times), yielding AUCs ({A_{j,r}}*{r=1}^R). Importance is (\Delta AUC_j = A_0 - \frac{1}{R}\sum_r A*{j,r}).

---

## 5. Adversarial threat model and attack formulations (ℓ∞, untargeted)

All attacks perturb the **standardized** input (\tilde{\mathbf{x}}). Let the per-sample loss be (\ell(\tilde{\mathbf{x}},y;\theta)) = binary cross-entropy with logits, as above. The perturbation is constrained to an ℓ∞ ball:
[
\mathcal{S}*\varepsilon(\tilde{\mathbf{x}}) = \left{\tilde{\mathbf{x}}' \in \mathbb{R}^F : |\tilde{\mathbf{x}}' - \tilde{\mathbf{x}}|*\infty \le \varepsilon\right}.
]
Optional **box constraints** in standardized space are applied after each step:

* **std_k**: (\tilde{x}'_j \leftarrow \mathrm{clip}(\tilde{x}'_j, -k, k)).
* **train_minmax**: (\tilde{x}'*j \in [\min*{\text{tr}} \tilde{x}*j,; \max*{\text{tr}} \tilde{x}_j]).

Define the projection (\Pi_{\mathcal{S}*\varepsilon,\mathcal{B}}(\cdot)) as the composition of ℓ∞ projection onto (\mathcal{S}*\varepsilon(\tilde{\mathbf{x}})) and optional box clamping (\mathcal{B}).

### 5.1 FGSM (one-step)

[
\tilde{\mathbf{x}}^{\text{adv}} = \Pi_{\mathcal{S}*\varepsilon,\mathcal{B}}!\Big(\tilde{\mathbf{x}} + \varepsilon\cdot \mathrm{sign}\big(\nabla*{\tilde{\mathbf{x}}}\ell(\tilde{\mathbf{x}},y;\theta)\big)\Big).
]

### 5.2 I-FGSM (iterative FGSM, no random start)

With step size (\alpha>0) and (T) steps (default (\alpha=\varepsilon/T) if not set):
[
\tilde{\mathbf{x}}^{(0)}=\tilde{\mathbf{x}},\quad
\tilde{\mathbf{x}}^{(t+1)}=\Pi_{\mathcal{S}*\varepsilon,\mathcal{B}}!\Big(\tilde{\mathbf{x}}^{(t)} + \alpha\cdot \mathrm{sign}\big(\nabla*{\tilde{\mathbf{x}}}\ell(\tilde{\mathbf{x}}^{(t)},y;\theta)\big)\Big).
]

### 5.3 Projected Gradient Descent (PGD, Madry et al.)

Same update as I-FGSM, but **random start** inside the ℓ∞ ball:
[
\tilde{\mathbf{x}}^{(0)}=\Pi_{\mathcal{S}_\varepsilon,\mathcal{B}}\big(\tilde{\mathbf{x}} + \mathbf{u}\big),\quad \mathbf{u}\sim \mathcal{U}([-\varepsilon,+\varepsilon]^F),
]
then iterate the I-FGSM step.

### 5.4 Reported perturbation magnitudes

For auditing, the scripts log per-sample (|\delta|_\infty) and (|\delta|_2), where (\delta=\tilde{\mathbf{x}}^{\text{adv}}-\tilde{\mathbf{x}}).

---

## 6. Evaluation protocol (clean vs. adversarial)

1. **Artifact loading:** Load `model_spec.json` (architecture and hyper-params), `model.pt`, and the global `scaler.joblib` + `feature_columns.json` + `split_indices.json`. The evaluation code verifies feature order and input dimensionality; it supports multiple JSON schemas for robustness.
2. **Split selection:** Use the chosen split indices (train/val/test). Labels are normalized to ({0,1}).
3. **Clean baseline:** Compute (p_\theta(\tilde{\mathbf{x}})), predict at threshold (0.5), and log full metric set + calibration plots.
4. **Adversarial crafting:** For each configured attack:

   * Craft (\tilde{\mathbf{x}}^{\text{adv}}) under ℓ∞-budget (\varepsilon) with clamping policy.
   * Compute probabilities, metrics, and summarize degradation relative to clean.
   * Write attack-specific JSON metrics and a compact CSV of example norms.
5. **Summary:** Aggregate a compact `attack_summary.csv` with key metrics for clean, FGSM, I-FGSM, and PGD.

All attacks and evaluations occur in standardized space; hence (\varepsilon,\alpha) are **z-score** budgets. Optional clamping ensures adversarial samples remain within statistically plausible standardized ranges.

---

## 7. Reproducibility and auditing

* **Determinism:** Python/NumPy/PyTorch RNGs are seeded; TF32 and AMP are enabled on CUDA for performance while preserving numerical stability.
* **Saved artifacts:**

  * **Models:** `models/DL-MLP/model.pt`; global preprocessor & split indices under `models/_global_dl/`.
  * **Specs & diagnostics:** `results_baseLineMLP_training/DL-MLP/model_spec.json`, per-split metrics JSON, threshold sweep on validation, test-at-opt-threshold, confusion/ROC/PR/calibration plots, permutation feature importance, outlier and drift reports, label stats, class-weights.
  * **Adversarial:** `results_attack_BaseLine/DL-MLP/_adv/metrics_*.json`, sample CSVs, and `attack_summary.csv`.
* **Schema robustness:** The evaluator tolerates multiple `feature_columns.json` and `split_indices.json` shapes and enforces exact training feature order, preventing silent mismatches.

---

## 8. Algorithms (concise pseudocode)

### 8.1 Trainer (Residual-MLP, binary)

```
Input: CSV, label_col, config
Split (stratified): I_tr, I_val, I_te  (70/10/20)
Fit scaler on X[I_tr]; transform X_tr, X_val, X_te
Compute pos_weight = N_neg / N_pos  (on train)

Build Residual-MLP per model_spec (hidden, activation, BN, residual)
for epoch = 1..E:
    train with AMP:
        for minibatch (xb, yb) in DataLoader(X_tr, y_tr):
            loss = BCEWithLogits(xb, yb; pos_weight)
            step AdamW; scheduler.step(...)
    val_auc = ROC_AUC( model(X_val) )
    early-stop on AUC with (min_delta, patience)

Evaluate on train/val/test → rich metrics + calibration + plots
Select τ* by max-F1 on val; evaluate test at τ*
Permutation ΔAUC importance on test
Persist model.pt, model_spec.json, metrics and diagnostics
```

### 8.2 Adversarial evaluation (FGSM / I-FGSM / PGD; ℓ∞, standardized space)

```
Load scaler, feature_columns, split_indices, model_spec, model.pt
X_raw, y = CSV[split]; X = scaler.transform(X_raw)

Define project(x_adv, x0, eps, clamp):
    x_adv ← clip(x_adv, x0 - eps, x0 + eps)
    if clamp == "std_k": x_adv ← clip(x_adv, -k, +k)
    if clamp == "train_minmax": x_adv ← clip(x_adv, train_min, train_max)
    return x_adv

Compute clean metrics

For each attack A in {FGSM, I-FGSM, PGD} with params (ε, α, T):
    For minibatch (xb, yb):
        if A=FGSM:
            g = sign(∇_x BCEWithLogits(model(xb), yb))
            x_adv = project(xb + ε*g, xb, ε, clamp)
        if A=I-FGSM:
            x_adv = xb
            repeat T: g = sign(∇_x L); x_adv = project(x_adv + α*g, xb, ε, clamp)
        if A=PGD:
            x_adv = project(xb + U(-ε,ε), xb, ε, clamp)
            repeat T: g = sign(∇_x L); x_adv = project(x_adv + α*g, xb, ε, clamp)

        Evaluate metrics on model(x_adv); record ||δ||∞, ||δ||₂ for samples
    Write per-attack JSON + sample CSV; update attack_summary.csv
```

---

## 9. Practical considerations and limitations

* **Standardized budgets:** (\varepsilon) is in z-score units; portability to raw feature ranges requires mapping via (\sigma_j).
* **Box constraints:** `std_k` constrains to ([-k,k]) per standardized feature; `train_minmax` uses train bounds. These provide plausibility constraints that prevent pathological excursions in low-variance features.
* **Imbalance handling:** `pos_weight` stabilizes training when positives are rare but may bias calibration; calibration metrics (ECE, Brier, CE) are therefore explicitly reported.
* **Permutation ΔAUC:** Captures *association with discrimination*, not causal importance; correlated features may share credit.
* **Robustness checks:** Strict verification of feature order and input dimensionality eliminates a common failure mode in tabular ML when columns drift or reorder between training and evaluation.

---

## 10. How to cite the core methods in a manuscript

* **Classifier:** Residual MLP with projection skips, batch normalization, dropout, AdamW, AMP, and AUC-based early stopping and scheduling.
* **Preprocessing:** Train-only standardization; stratified splits with persisted indices; class weighting by inverse prevalence.
* **Diagnostics:** Label statistics, IsolationForest outlier fractions, train–test PSI/KS, calibration metrics (ECE, Brier, CE), ROC/PR summaries, and permutation ΔAUC importances.
* **Adversarial evaluation:** ℓ∞ untargeted FGSM, I-FGSM, and PGD in standardized space, with ℓ∞ projection and optional feature-wise clamping (`std_k` or train min–max). Reporting includes degradation in discrimination/calibration and perturbation norms.

---

## 11. Mathematical summary (compact)

* Logit (s(\tilde{\mathbf{x}})=f_\theta(\tilde{\mathbf{x}})), probability (p=\sigma(s)=1/(1+e^{-s})).
* Weighted BCE:
  [
  \ell(\tilde{\mathbf{x}},y)= -\texttt{pos_weight}\cdot y\log p -(1-y)\log(1-p).
  ]
* FGSM: (\tilde{\mathbf{x}}^{\text{adv}}=\Pi(\tilde{\mathbf{x}}+\varepsilon,\mathrm{sign}(\nabla_{\tilde{\mathbf{x}}}\ell))).
* I-FGSM/PGD: (\tilde{\mathbf{x}}^{(t+1)}=\Pi(\tilde{\mathbf{x}}^{(t)}+\alpha,\mathrm{sign}(\nabla_{\tilde{\mathbf{x}}}\ell))), with/without random start.
* ECE: (\sum_m \frac{|B_m|}{n},|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)|).
* Brier: (\frac{1}{n}\sum_i (p_i-y_i)^2).
* PSI: (\sum_b (q_b-p_b)\log\frac{q_b}{p_b}).

---

### Where this fits in a Q1-grade Methods section

This description slots cleanly into a **Methods** (training, diagnostics, threat model, attacks) and **Evaluation** section (metrics, calibration, feature importance), with **Appendix** figures for calibration curves, PSI/KS tables, and permutation importances. Attack parameter grids ((\varepsilon,\alpha,T)) can be tabled, and a robustness ablation can vary clamping modes.

---

# Output-to-Script mapping (for your reference)

* **Trainer (`<repo>/[this trainer script]`)**

  * Saves model weights → `models/DL-MLP/model.pt`
  * Saves global artifacts → `models/_global_dl/{scaler.joblib, feature_columns.json, split_indices.json}`
  * Saves specs & diagnostics → `results_baseLineMLP_training/DL-MLP/`

    * `model_spec.json`, `metrics_{train,val,test}.json`
    * `thresholds_val.csv`, `metrics_test_at_opt_threshold.json`
    * `confusion_matrix.{json,png}`, `roc_curve.png`, `pr_curve.png`
    * `calibration.png`, `calibration_stats.txt`
    * `feature_importance.{csv,png}`
    * Global: `results_baseLineMLP_training/_global_dl/{data_quality.json, drift_report.{csv,json}, outliers.json, label_stats.json, class_weights.json}`

* **Adversarial evaluator (`attack_baseLine.py`)**

  * Reads: `models/_global_dl/*`, `models/DL-MLP/model.pt`, and (optionally) `results_baseLineMLP_training/DL-MLP/model_spec.json`
  * Writes under `results_attack_BaseLine/DL-MLP/_adv/`:

    * `metrics_clean.json`
    * `metrics_fgsm_eps{ε}.json`
    * `metrics_ifgsm_eps{ε}_a{α}_s{T}.json`
    * `metrics_pgd_eps{ε}_a{α}_s{T}.json`
    * `sample_adv_{fgsm,ifgsm,pgd}_*.csv`
    * `attack_summary.csv`
    * `attack_config.json`

# Adversarially-Trained Defensive Distillation for Tabular Binary Classification — Technical Specification

## 1. Problem formulation

We consider a binary classifier (f_\theta:\mathbb{R}^d!\to!\Delta^1) (two-logit softmax; positive class “1”) trained on i.i.d. samples ((x,y)\sim \mathcal{D}), (y\in{0,1}). Robustness is evaluated against (L_\infty) perturbations in **standardized** feature space (post-`StandardScaler` fit on the train split), additionally clipped to per-feature “box” bounds derived from the training data. For a given standardized input (z=\operatorname{std}(x)), we define the admissible set
[
\mathcal{S}(z;\varepsilon) ;=; \big{ z' \in \mathbb{R}^d ;:; |z'-z|_\infty \le \varepsilon,\quad \ell \le z' \le u \big},
]
where (\ell,u\in\mathbb{R}^d) are element-wise lower/upper bounds computed as exact train-min/train-max or ((q,1!-!q)) train quantiles.

The robust risk minimized in spirit is
[
\min_{\theta}; \mathbb{E}*{(x,y)\sim\mathcal{D}} \big[, \lambda, \underbrace{ \max*{z'\in\mathcal{S}(z;\varepsilon)} \mathcal{L}\big(f_\theta(z'),y\big)}*{\text{adversarial term}} ;+; (1-\lambda), \underbrace{\mathcal{L}\big(f*\theta(z),y\big)}*{\text{clean term}} \big],
]
with (\lambda\in[0,1]) realized stochastically via an **adversarial batch ratio** (cfg `adv_ratio`). Attack inner maximization is approximated with FGSM ((1) step) or PGD (multi-step, optional random start), and projection back into ([\ell,u]\cap B*\infty(z,\varepsilon)).

In addition, we introduce **defensive distillation**: a temperature-softened **teacher** (f_T) supervises a **student** (f_S) via a blended hard/soft objective, optionally on the *same adversarial inputs* (adversarial distillation).

---

## 2. Data standardization and bounds

Let (\mu,\sigma) be per-feature mean and std computed **only on training indices**. The standardization operator is
[
z ;=; \operatorname{std}(x) ;=; \frac{x-\mu}{\sigma}.
]
Per-feature clip bounds ((\ell,u)) in standardized space are computed on ({z_i}*{i\in \text{train}}) as
[
\ell_j = Q*{q}(z_{\cdot j}),\quad u_j = Q_{1-q}(z_{\cdot j}), \quad\text{with }q\in[0,0.5]\ (\text{default }0),
]
or exact min/max when (q=0). These bounds are persisted and reused across training/evaluation.

---

## 3. Model architecture

Both teacher and student share a **Residual MLP** backbone with optional batch-norm and dropout, and a two-logit head:

* Residual block (width (h)): (z\mapsto \phi\big(\operatorname{BN}(W_2,\phi(\operatorname{BN}(W_1 z))) + Pz\big)), where (P) is identity or a learned projection if dimensions change, (\phi\in{\text{ReLU},\text{GELU},\text{SiLU}}).
* Head: (\mathrm{logits}=W_o,h(z) + b\in\mathbb{R}^{2}), probabilities via (\operatorname{softmax}).

---

## 4. Training objectives

### 4.1 Teacher (temperature-softened CE)

Given temperature (T\ge 1) and logits (g_T(z)=\mathrm{logits}*T(z)),
[
\mathcal{L}*\text{teacher}(z,y) ;=; \operatorname{CE}*T!\big(y,\ g_T(z)\big);=; -!\sum*{c\in{0,1}} \mathbf{1}[y=c]; \log \sigma_T!\big(g_T(z)\big)_c,
]
with (\sigma_T(\xi)=\operatorname{softmax}(\xi/T)). Adversarial training is enabled by crafting (z^\star\in\mathcal{S}(z;\varepsilon)) against this temperature-CE and feeding (g_T(z^\star)) through the same loss.

**Attack generation** (PGD-like, (k) steps, step size (\alpha), random start optional):
[
\begin{aligned}
z^{(0)} &=
\begin{cases}
z + \operatorname{Unif}[-\varepsilon,\varepsilon]^d & \text{if random start}\
z & \text{otherwise}
\end{cases}\
z^{(t+1)} &= \Pi_{[\ell,u]\cap B_\infty(z,\varepsilon)}\Big( z^{(t)} + \alpha\cdot \operatorname{sign}\big(\nabla_{z}\operatorname{CE}_T(y,g_T(z^{(t)}))\big)\Big),
\end{aligned}
]
with (\Pi) the element-wise projection onto the feasible set; FGSM corresponds to (k=1,\ \alpha=\varepsilon).

### 4.2 Student (hard labels + distillation)

Let (g_S(z)) be student logits, (g_T(z)) teacher logits (frozen). Define
[
\mathcal{L}_\text{student}(z,y) ;=; \alpha\cdot \operatorname{CE}\big(y, g_S(z)\big);+; (1-\alpha)\cdot T^2\cdot \operatorname{KL}!\left(\sigma_T\big(g_T(z)\big),\Big|, \sigma_T\big(g_S(z)\big)\right).
]
The (T^2) factor preserves gradient scale under temperature smoothing. When **adversarial distillation** is enabled, the same (z^\star) used for the student forward pass is also fed into the teacher to produce the soft targets (\sigma_T(g_T(z^\star))).

### 4.3 Early stopping & learning-rate scheduling

Validation AUC-ROC on the clean validation split is used for early stopping with patience (p) and minimum improvement (\delta). Schedulers supported: cosine, step, and ReduceLROnPlateau (AUC mode).

---

## 5. Evaluation protocols

### 5.1 Clean and adversarial performance

For any model (f), we compute probabilities (p=\Pr(y=1|x)) and binarize at:

* fixed threshold (0.5),
* (t_{F1}): argmax of F1 on the **clean validation** split,
* (t_{J}): Youden’s (J=\text{TPR}+\text{TNR}-1) maximizer on the clean validation split.

On a given split (val/test), we report:

* Accuracy, Precision, Recall, F1, Balanced Accuracy, MCC, Cohen’s (\kappa),
* ROC-AUC, PR-AUC (OvR not needed for binary), Brier score, cross-entropy,
* ECE (expected calibration error) with (B) equal-width bins:
  [
  \operatorname{ECE} ;=; \sum_{b=1}^B \frac{n_b}{N}, \big|\operatorname{acc}(b)-\operatorname{conf}(b)\big|.
  ]
  We also log confusion matrices and **flip rate** between clean and adversarial predictions at threshold (0.5).

### 5.2 Attack suites (standardized space)

Two complementary modes:

1. **Surrogate attacks** (fast, linear): train a logistic regression (\hat{w},\hat{b}) on standardized features (z) and labels (y). For batch (Z) with labels (y), the IFGSM/PGD linearized update uses the signed gradient proxy:
   [
   Z \leftarrow \operatorname{clip}*{[\ell,u]\cap B*\infty(Z_0,\varepsilon)} !\left(Z ;+; \alpha\cdot \operatorname{sign}\big( \operatorname{sigmoid}(Z\hat{w}+\hat{b})-y \big)\odot \operatorname{sign}(\hat{w})\right),
   ]
   iterated (k) times ((k!=!1) yields FGSM).

2. **White-box student attacks** (exact gradients): run PGD/IFGSM against (f_S) using CE(y, (g_S(\cdot))) with optional random start and the same projection operator as §4.1.

All perturbations are crafted in **z-space**, then optionally inverted for downstream modules.

### 5.3 External detector and decision fusion

An optional **external adversarial detector** (\delta:\mathbb{R}^{d}!\to![0,1]) (e.g., LightGBM) consumes **original-scale** features (inverse-transformed from (z)). Detector threshold (\tau) is selected by one of several policies using clean vs adversarial detector scores ((s_{\text{nat}}, s_{\text{adv}})):

* **FPR budget**: choose (\tau) with (\text{FPR}(\tau)\le B) and maximal (\text{TPR}(\tau)).
* **Min-FP @ TPR(\ge T)**: among thresholds meeting a TPR floor, minimize FPR.
* **Cost-sensitive**: minimize (C(\tau)=c_\text{fp},\text{FPR}(\tau)+c_\text{fn},\text{FNR}(\tau)).
* **Max (J)**: maximize Youden’s (J(\tau)).
* **EER**: minimize (|\text{FPR}(\tau)-\text{FNR}(\tau)|).

Given the student’s 0.5-threshold decision ( \hat{y}*S\in{0,1}) and detector flag ( \hat{a}*\delta = \mathbf{1}[s\ge\tau]), a **union rule** flags an input as “positive/accept” if either the student predicts positive or the detector flags it:
[
\hat{y}_{\text{union}} ;=; \hat{y}*S ;\lor; \hat{a}*\delta.
]
This preserves detector sensitivity to adversarial artifacts while maintaining model positives.

---

## 6. Algorithms (concise pseudocode)

### Algorithm 1 — Teacher training with temperature CE (adv-optional)

1. Build Residual-MLP (f_T).
2. For each epoch:
   a. For each mini-batch ((z,y)) in standardized train data:
     • With prob. ( \rho=) `adv_ratio` (and if adv enabled), craft (z^\star) by PGD over (\mathcal{S}(z;\varepsilon)) using (\operatorname{CE}_T). Else set (z^\star!=z).
     • Descend on ( \operatorname{CE}_T\big(y, g_T(z^\star)\big)) with AMP and scheduler.
   b. Compute clean val AUC; update early-stopping.
3. Save best state and calibration artifacts.

### Algorithm 2 — Student training with adversarial distillation

1. Build Residual-MLP (f_S). Freeze (f_T) at its best state.
2. For each epoch, each mini-batch ((z,y)):
   a. If adv enabled, craft (z^\star) by PGD over (\mathcal{S}(z;\varepsilon)) **against the student**. Else set (z^\star!=z).
   b. Compute teacher logits (g_T(z^\star)) (no gradient).
   c. Compute (\mathcal{L}_\text{student}(z^\star,y)) with (\alpha) and (T); update (f_S).
   d. Validate on clean val and early-stop by AUC.
3. Save best student and diagnostics.

### Algorithm 3 — Surrogate attack (linear; z-space)

1. Fit logistic regression ((\hat{w},\hat{b})) on standardized train subset.
2. For each test batch (Z) with labels (y), iterate (k) times:
   (Z\leftarrow \operatorname{clip}\big(Z + \alpha,\operatorname{sign}( \operatorname{sigmoid}(Z\hat{w}+\hat{b})-y)\odot\operatorname{sign}(\hat{w})\big)).

### Algorithm 4 — Detector threshold selection (ROC sweep)

1. Gather detector scores on clean (S_\text{nat}) and adversarial (S_\text{adv}).
2. Evaluate ((\text{FPR},\text{TPR},\text{FNR})) over a grid of (\tau).
3. Pick (\tau) according to the configured policy (FPR budget, min-cost, max-(J), EER, etc.).
4. Report clean FPR, ADV TPR, and union decision rates.

---

## 7. Implementation details that affect reproducibility

* **Standardization**: all attacks and clamping operate **after** `StandardScaler` fit on the training split; detector features are computed by inverse-transforming back to original scale.
* **Clamping**: every PGD step is projected onto both the (L_\infty) ball and the per-feature box ([\ell,u]); this eliminates drift into out-of-distribution regions exaggerated by scaling.
* **Thresholding**: (t_{F1}) and (t_J) are obtained from *clean validation* and then applied to clean/adversarial test; this prevents leakage from the test split.
* **Calibration**: Brier, CE, and ECE with (B=15) bins are logged; calibration curves and statistics are saved per model.
* **Generalization gaps**: the trainer emits accuracy/AUC gaps (train→val/test) for both teacher and student to quantify overfitting or robustness trade-offs.
* **Mixed precision & schedulers**: CUDA AMP is used when available; schedulers include ReduceLROnPlateau keyed to validation AUC in teacher/student loops.

---

## 8. What the defense buys you (conceptual)

* **Temperature smoothing** in the teacher softens decision boundaries and conveys “dark knowledge” via softened targets; the (T^2) factor keeps distillation gradients well-scaled.
* **Adversarial distillation** aligns the student’s representation with the teacher **on perturbed inputs**, encouraging local Lipschitzness where attacks live.
* **Standardized-space PGD + per-feature clamping** enforces realistic perturbations across heterogeneous tabular scales, avoiding artefacts from raw-scale updates.
* **Detector fusion** offers a tunable *operating point*: e.g., by imposing an FPR budget on clean traffic, you maximize recall on adversarial traffic without drowning in false alarms; the union rule improves coverage with minimal changes to primary classification.

---

## 9. Key formula summary

* **Standardization**: (z=(x-\mu)/\sigma).
* **Feasible set**: (\mathcal{S}(z;\varepsilon)={z':|z'-z|_\infty\le\varepsilon, \ \ell\le z'\le u}).
* **Teacher loss**: (\mathcal{L}_T=\operatorname{CE}_T(y,g_T(z^\star))).
* **Student loss**: (\mathcal{L}_S=\alpha,\operatorname{CE}(y,g_S(z^\star))+(1-\alpha)T^2,\operatorname{KL}(\sigma_T(g_T(z^\star))|\sigma_T(g_S(z^\star)))).
* **PGD step**: (z^{(t+1)}=\Pi_{[\ell,u]\cap B_\infty(z,\varepsilon)}\big(z^{(t)}+\alpha,\operatorname{sign}(\nabla_z \mathcal{L})\big)).
* **Youden index**: (J=\text{TPR}+\text{TNR}-1).
* **ECE**: (\sum_{b=1}^{B}\frac{n_b}{N},|\operatorname{acc}(b)-\operatorname{conf}(b)|).
* **Cost-sensitive (\tau)**: (\tau^\star=\arg\min_\tau ; c_\text{fp},\text{FPR}(\tau)+c_\text{fn},\text{FNR}(\tau)).

---

## 10. Reporting & artifacts (for paper figures/tables)

* **Clean vs Adversarial**: For both teacher and student, report metrics on clean test at ({0.5,t_{F1},t_J}) and adversarial test crafted with FGSM/IFGSM/PGD under the same thresholds (use (t_{F1},t_J) from clean-val as fixed operating points).
* **Curves/plots**: ROC, PR, calibration curves, confusion matrices; add bar plots of flip rate and of (\ell_\infty) statistics ((\text{mean},\text{max})) from the attack diagnostics.
* **Detector section**: ROC-like sweep for the detector on (clean vs ADV) with chosen policy; show a small table of FPR on clean, TPR on ADV, and the union rule’s corresponding rates.
* **Ablations**: (i) with/without adversarial training of teacher; (ii) with/without adversarial distillation; (iii) surrogate vs white-box PGD; (iv) quantile clipping (q\in{0,10^{-3}}).

---

## 11. Limitations and scope (for positioning)

* **Threat model**: (L_\infty)-bounded, feature-wise box-constrained perturbations in standardized space; transformation back to raw feature domain is linear and may not directly encode domain constraints (e.g., integers or categorical structures).
* **Surrogate linearity**: the LR surrogate is a strong but stylized gradient proxy; results should be complemented by true white-box PGD on the student (provided) and, optionally, transfer from a non-linear surrogate.
* **Detector reliance**: performance depends on cross-domain alignments between standardized and original scales and on detector feature parity; threshold policies must be tied to deployment costs.

---

## 12. Reproducibility checklist (minimal)

* Fix `random_state/seed`; persist (\mu,\sigma), feature order, split indices, and ([\ell,u]).
* Log exact attack configs: ((\varepsilon,\alpha,k,\text{rand_init})).
* Persist validation-derived thresholds ((t_{F1},t_J)) used for all test metrics.
* Save model specs (hidden sizes, activations, residual/bn flags, parameters) and optimizer/scheduler details.
* Report compute context (CUDA/CPU, AMP on/off, batch sizes).

---

# (separate) Script → outputs quick map

* **Train_AdversarialTraining.py**

  * Models: `models_advTranied/_global_dl/{scaler.joblib, feature_columns.json, split_indices.json, scaled_feature_bounds.json}`, `models_advTranied/DistillTeacher-MLP/model.pt`, `models_advTranied/DistillStudent-MLP/model.pt`
  * Results:

    * `results_advTranied/DistillTeacher-MLP/` → `metrics_{train,val,test}.json`, `thresholds_val.csv`, `metrics_test_at_opt_threshold.json`, `thresholds_val_adv.csv`, `metrics_{val,test}_adv*.json`, `confusion_matrix.png/json`, `roc_curve.png`, `pr_curve.png`, `calibration.png`(+stats), `model_spec.json`, `classification_report.txt`
    * `results_advTranied/DistillStudent-MLP/` → same schema as teacher
    * `results_advTranied/generalization_gaps_teacher_student.json`

* **attack_evaluate_distilled_student_binary.py**

  * Root: `results_distill_student_binary/`
  * `without_detector/{FGSM,IFGSM,PGD}.json` → attack config, clean baseline (incl. (t_{F1},t_J)), attack diagnostics (L∞ stats, flip rate), adversarial metrics at (0.5,t_{F1},t_J), confusion@0.5
  * `with_detector/{FGSM,IFGSM,PGD}.json` → includes detector score summaries, chosen (\tau) and policy rationale, FPR on clean, TPR on ADV, and union (student OR detector) rates; plus same student-only metrics as above
  * Optional: `{FGSM,IFGSM,PGD}_adv_samples.csv` (if `save_adv_csv=True`) containing inverse-transformed adversarial samples with labels and model probabilities.

