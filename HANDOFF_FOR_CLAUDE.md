# LeafScan: handoff brief (read this first)

You are taking over a university computer-vision project in its last stretch. You can't see the project folder, so this file is your source of truth. Ask the student (Younes) to paste or attach any file you need; section 9 lists the useful ones.

**Tonight's goals**
1. Add **3 more crops** (fruits or vegetables important in Tunisia, ideally around Sfax) to the same continual-learning model, without forgetting olive and apple.
2. Build the **final presentation**.

---

## 1. The project in a paragraph

**LeafScan** is a group project for the Computer Vision course at ENIS (École Nationale d'Ingénieurs de Sfax, Tunisia). The team is Wajdi Trichelli, Med Aziz Smieh and Younes Hammami.

A farmer photographs a leaf, picks the crop, and gets:
- a disease diagnosis;
- a Grad-CAM heatmap showing where the model looked;
- treatment advice in French.

It started as an **olive-leaf** classifier (EfficientNet-B0). It is now becoming a **multi-crop model built by continual learning**: one shared EfficientNet-B0 backbone, one classification head per crop, and new crops added one at a time without forgetting the old ones.

The research angle is a **Fisher-guided, metaplasticity-inspired** update rule (section 5). It is compared with plain fine-tuning, EWC, a frozen backbone and a separate model per crop.

## 2. Environment and ground rules

- **Local machine:** Windows 11, Python 3.12, `.venv/` at the project root (`to_hedi`, inside OneDrive). CPU only. Run scripts from the project root as `.venv\Scripts\python src\<script>.py`.
- **Training happens on Kaggle** (GPU T4, Internet on for ImageNet weights). No full training locally. The local machine is for code, unit tests and tiny smoke runs only (`--max-per-split 24 --img-size 96`).
- **Kaggle workflow:**
  1. A code bundle zip is uploaded as a private Kaggle dataset.
  2. A notebook takes as inputs the data and that code dataset.
  3. **Save Version → Save & Run All**.
  4. Results come from the saved version's **Output** tab, not from the editor's `/kaggle/working`, which disappears when the session stops.
  5. Stop the interactive session after testing, since it uses GPU quota.
- **Git:** everything up to now is committed on `main` (last commit `58de4c2`). **Do not push.** Commit only when the student asks. Model weights (`*.pth`, `*.pt`), `data/` and `kaggle/*.zip` are git-ignored.
- **Language:** code comments, notebooks, advice and app text are in **French**. Write anything user-facing in French.
- **Downloaded datasets are untrusted:** read them with `python -I` and never execute anything from them.
- The `web/` app (Flask + HTML) still uses an old, generic plant model. Updating it was postponed; it is not tonight's priority.

## 3. Folder layout (current)

```
to_hedi/
├── config/
│   ├── classes.json          olive classes (index = model output index) + French advice
│   └── classes_apple.json    apple classes + French advice
├── data/                     (git-ignored)
│   ├── olive/{train,test}/<class>/ + splits.json
│   └── apple/images/ + train.csv + splits.json
├── src/
│   ├── paths.py              all paths; CROP_CLASS_FILES = {"olive": ..., "apple": ...}
│   ├── model.py, data.py, train_cnn.py     olive single-crop pipeline (finished, keep intact)
│   ├── predict.py, gradcam.py, gradcam_samples.py, visualise.py
│   ├── multihead.py          MultiHeadNet: shared backbone + one head per crop
│   ├── metaplasticity.py     Fisher estimators, m calibration, MetaplasticUpdate, EWCPenalty
│   ├── apple_data.py         apple split builder with duplicate grouping
│   └── train_continual.py    olive → apple experiment runner (all methods)
├── tests/test_continual.py   11 unit tests, ~3.5 s on CPU: .venv\Scripts\python -m unittest discover -s tests
├── kaggle/
│   ├── leafscan_kaggle.ipynb        olive notebook (source, no outputs)
│   ├── leafscan_continual.ipynb     olive → apple notebook (source, no outputs)
│   ├── build_code_zip.py            builds the olive code zip
│   └── build_continual_zip.py       builds kaggle/leafscan_continual_code.zip (src, config, splits, olive model)
├── notebooks/
│   ├── olive_kaggle_run.ipynb           executed olive run, with outputs
│   └── metaplasticity_kaggle_run.ipynb  executed olive → apple run, with outputs
├── results/
│   ├── results_efficientnet_b0.json, results_custom.json, *_efficientnet_b0.png, ...   olive
│   ├── results_continual.json        olive → apple summary (all 11 runs)
│   └── continual/                    curves, trade-off plot, Fisher plot, run_<name>.json
├── models/                   (git-ignored)
│   ├── best_efficientnet_b0.pth      THE olive model (starting point of everything)
│   └── continual/{naive,meta_top1pct,ewc_x1,separate}__best.pth   two-head olive+apple models
├── CLAUDE_REVIEW.md, PROJECT_CONTEXT.md   older briefs (olive phase); this file supersedes them
└── requirements.txt
```

## 4. Stage 1, olive (finished)

- **Data:** Kaggle "Olive Leaf Image Dataset" (`habibulbasher01644/olive-leaf-image-dataset`), photographed in Turkey. Single leaves on a plain background.
- **Classes:** `Healthy`, `olive_peacock_spot` (Spilocaea oleagina), `aculus_olearius` (olive mite).
- **Cleaning:** MD5 + perceptual-hash duplicate removal. 106 test images leaked into train and were removed. The validation set is 15% of the deduplicated train set.
- **Splits:** train 2242 / val 396 / test 573.

| Model | Test acc | Best val acc | Per-class F1 (Healthy / peacock / aculus) |
|---|---|---|---|
| **EfficientNet-B0** (ImageNet, 3 head-only epochs + full fine-tune) | **94.59** | 98.74 | 91.8 / 95.7 / 94.8 |
| Custom CNN from scratch (4 conv blocks) | 84.29 | 91.16 | 75.0 / 88.8 / 84.3 |

Grad-CAM, confusion matrices and curves are in `results/`. The validation–test gap (98.7 vs 94.6) is probably a photo-session shift between the original train and test folders.

## 5. Stage 2, olive → apple continual learning (finished)

### Data
- **Apple:** Kaggle competition **plant-pathology-2020-fgvc7**. Its rules must be accepted; it is added in Kaggle under *Add Input → Competitions*.
  - Do **not** use the "plantpathology2020fgvc7pickles" copy: it lacks the JPEGs.
- **Classes:** `healthy`, `multiple_diseases`, `rust`, `scab`.
- **Duplicates:** near-duplicates are grouped (union-find over MD5 / pHash ≤ 14 / dHash ≤ 14) **before** splitting with StratifiedGroupKFold, so no leaf appears in two splits. 24 groups are kept together, and 2 images with conflicting labels are excluded.
- **Splits:** train 1273 / val 273 / test 273. `multiple_diseases` has only 13 val and 13 test images.

### Architecture (`multihead.py`)
- `MultiHeadNet`: EfficientNet-B0 `features` + avgpool, then `heads = ModuleDict{crop: Dropout(0.2) + Linear(1280, K)}`. `forward(x, crop)`.
- It is built from the olive checkpoint, and its olive predictions are bit-identical to the original model's (tested).
- **BatchNorm is fully frozen:** running statistics *and* γ/β. A `train()` override keeps BN in eval mode (tested). Without this, BN statistics would drift to apple images and silently change olive predictions.

### Method (`metaplasticity.py`)
This is a *Fisher-guided, metaplasticity-inspired adaptation*, **not** an exact implementation of Laborieux et al. (2021).

- **Importance:** Ω = the diagonal Fisher of the olive task over the shared non-BN backbone weights.
  - **Per-sample empirical Fisher** is the default: batch size 1, true labels, eval mode, all 2242 olive train images, 90 s on a T4.
  - "True" Fisher (labels sampled from the softmax) and a mini-batch approximation are computed only as comparisons.
- **Plasticity factor:** `f = 1 − tanh²(m·Ω)`. The step is applied **after Adam**: `θ ← θ_before + f·(θ_after_Adam − θ_before)`.
  - m = 0 gives exactly plain fine-tuning, bit for bit (tested).
  - Heads are not scaled.
  - Adam's moments are still computed from unscaled gradients. This is documented on purpose.
- **Calibration:** `m = atanh(√0.5) / Ω_q` with q = 1 − protect_frac, so exactly `protect_frac` of the weights get f < 0.5. The grid is protect_frac ∈ {1%, 5%, 20%, 50%}.
- **EWC baseline:** `λ/2 · Σ F(θ−θ*)²`, using the same Fisher, with λ = mult × N_fisher and mult ∈ {1, 10, 100, 1000}.
- **Other baselines:**
  - **naive:** m = 0;
  - **frozen:** only the apple head trains;
  - **separate:** a fresh ImageNet EfficientNet-B0 trained on apple only.

### Protocol (identical for every run)
- 12 epochs: 3 head-only at lr 1e-3, then 9 full at lr 1e-4.
- Adam with weight decay 1e-4; ReduceLROnPlateau (patience 2) on apple val loss.
- Class-weighted cross-entropy, batch 32, 224 px, seed 42.
- A new optimizer for each phase and each experiment.
- **Checkpoint selection:**
  - *Constrained:* the best apple val macro-F1 among epochs where olive val acc ≥ reference − 2 points (floor 96.74).
  - *Unconstrained:* the best apple val macro-F1 overall.
  - If no epoch meets the constraint, this is reported explicitly.
- **Metrics:** accuracy, macro-F1, per-class recall and confusion matrices for both crops.

### Results (Kaggle T4, single seed, 18 min of training for 11 runs)
Olive reference before apple training: test acc 94.59, macro-F1 94.12. Every run met the 2-point constraint, so constrained = unconstrained.

**Test set:**

| Run | Apple acc | Apple macro-F1 | Olive test acc | Lowest olive val acc during training |
|---|---|---|---|---|
| naive (m=0) | **94.87** | **88.24** | 94.76 | **95.2** (below the floor 4 times) |
| meta top 1% (picked by val) | 91.94 | 82.79 | 94.59 | 96.5 |
| meta top 5% | 91.94 | 82.93 | 95.64 | **98.5** (flat) |
| meta top 20% | 92.67 | 82.76 | 95.11 | 98.7 |
| meta top 50% | 92.31 | 82.78 | 95.11 | 98.7 |
| EWC ×1 (picked by val) | 91.58 | 83.03 | 95.64 | 97.0 |
| EWC ×10 | 91.94 | 82.58 | 95.11 | 98.0 |
| EWC ×100 | 89.74 | 80.18 | 94.59 | 98.2 |
| EWC ×1000 | 89.74 | 78.07 | 94.76 | 98.5 |
| frozen backbone | 87.55 | 74.53 | 94.59 | 98.7 |
| separate model | 91.58 | 80.93 | (olive model untouched) | — |

**Fisher diagnostics:**
- The distribution is very heavy-tailed: the top 1% of weights hold 74% of the total importance, concentrated in the first layers.
- Empirical vs true Fisher: Spearman 0.92. Empirical vs mini-batch: 0.99.

**Honest reading (use this framing in the presentation):**
1. Forgetting is **mild** in this design. Separate heads, frozen BN and a small learning rate already prevent most of it: naive fine-tuning loses at most about 3.5 points on olive validation.
2. **On the validation trajectories, metaplasticity does what it should.** meta 5% keeps olive within 0.2 points of the reference for the whole run, while naive dips below the 2-point floor 4 times. EWC behaves similarly.
3. **On test, no method beats naive.** Naive's best-apple checkpoint (epoch 6) happened before its drift, so checkpoint selection did the protecting. With one seed and 273 test images, the gaps are within noise: 3 points is about 8 images, and the `multiple_diseases` class has 13 images, so 1 image is 7.7 recall points.
4. Both validation-picked settings sit at the weakest-regularisation edge of their grid, which is consistent with "little forgetting to prevent".

**Known cosmetic issues:**
- In `continual_curves.png` and `continual_tradeoff.png`, naive and the separate model share the same blue (11 runs, 10 default colours).
- The trade-off legend lists "constrained" and "unconstrained" twice even though they are identical.
- Fix by redrawing from the JSON (`plot_curves` and `plot_tradeoff` in `train_continual.py`); no re-run is needed.

## 6. Tonight, task A: add 3 more crops

### Choosing the crops: data availability decides
Sfax's signature crops besides olive are **almond, pistachio and pomegranate**. As far as we know, none of them has a solid public *leaf-disease* dataset. Pomegranate datasets are mostly photos of the fruit, not the leaf. So pick crops that matter in Tunisia **and** have usable leaf-disease data. Candidates, to be **verified on Kaggle before committing**:

| Crop | Why Tunisia | Likely dataset | Notes |
|---|---|---|---|
| **Tomato** | Tunisia's main vegetable (greenhouses, processing tomato for paste and harissa) | PlantVillage (tomato subset, about 10 classes) | Lab photos on a plain background, so very easy (~99%). Cap the images per class for time. |
| **Grape** | Vineyards (Cap Bon, north), table grapes | PlantVillage (grape: black rot, esca, leaf blight, healthy) | Same dataset as tomato, so only one Kaggle input. |
| **Pepper** | Core of Tunisian cuisine (harissa) | PlantVillage (bell pepper: bacterial spot, healthy) | Only 2 classes. |
| **Citrus** | Cap Bon oranges (maltaise), major export | "Citrus leaves" (black spot, canker, greening, healthy, about 600 images; also in TensorFlow Datasets) | Small dataset. |
| **Date palm** | South Tunisia (Deglet Nour), major export | Date-palm leaf-disease datasets exist (Kaggle/Mendeley) | Check quality and licence. |

**Suggested pick for a one-night deadline:** **tomato + grape** (both from PlantVillage, one input, reliable) + **citrus** (or pepper as a safe fallback, also from PlantVillage). Confirm the choice with the student.

Things to watch:
- PlantVillage is known to contain near-duplicates and augmented copies. Reuse the duplicate-grouping approach of `apple_data.py`.
- Subsample to about 300–500 train images per class so a run stays around 20–30 min on a T4.

### Code changes needed
`train_continual.py` currently assumes exactly **two crops** (the names "olive" and "apple" are hard-coded about 125 times). To go to 5 crops:

1. **Generic data module:** generalise `apple_data.py` into something like `crop_data.py` with one split builder per source:
   - folder-per-class datasets (PlantVillage, citrus) as well as the CSV format;
   - the same duplicate grouping and StratifiedGroupKFold split;
   - fixed `splits.json` per crop under `data/<crop>/`;
   - add `config/classes_<crop>.json` (French labels, colours, `advice_fr` {status, treatment, action, prevention}; **mark the advice as needing agronomist review**) and register it in `paths.CROP_CLASS_FILES`.
2. **Sequential training:** olive → apple → crop3 → crop4 → crop5. Each stage starts from the previous stage's chosen model and adds one head (`MultiHeadNet.add_head`).
3. **Importance over all previous crops:** after each stage, compute the per-sample Fisher of the crop just learned, using its own head and train split, and **accumulate** it into Ω. A sum is the standard choice; a running max is an alternative. Then recalibrate m on the accumulated Ω with the same protect_frac rule. EWC uses the same accumulated Fisher, with the anchor at the end of the previous stage.
4. **Retention constraint:** **every** previous crop must stay within 2 points of its own reference val accuracy (its accuracy right after it was learned). Report per-crop forgetting after each stage, and the final accuracy matrix (rows = stage, columns = crop).
5. **Scope cut for tonight:** run **naive vs meta (protect 5%) vs frozen**, plus EWC at one λ if time allows. Skip the full grids and the separate models. Meta 5% is chosen because it had the most stable olive retention in stage 2; say this openly, since validation had picked 1%. Use a fixed epoch budget (e.g. 8: 2 head-only + 6 full) and the existing `--benchmark` idea to estimate time first.
6. **Keep it intact:** do not modify the olive pipeline (`train_cnn.py`, `model.py`, `data.py`) or break the existing olive → apple results. Add new code next to it.
7. **Tests:** extend `tests/test_continual.py` with:
   - adding a third head leaves the first two heads' outputs unchanged;
   - the accumulated Fisher equals the sum of the per-crop Fishers;
   - m = 0 still matches plain fine-tuning bit for bit.
8. **Kaggle:**
   - Generalise `build_continual_zip.py` to include all crops' splits and class files, plus the **chosen olive+apple checkpoint** as the stage-3 starting point (`models/continual/*.pth`).
   - Write a new notebook (copy the structure of `kaggle/leafscan_continual.ipynb`: find inputs → symlink into a workspace → verify every split image exists → benchmark → full run → figures → export zip).
   - Inputs: olive dataset, plant-pathology-2020-fgvc7, the new crop datasets and the code dataset.

## 7. Tonight, task B: the presentation

Probably in French; check with the team. Here is a suggested outline of about 12–15 slides.

1. **Title:** LeafScan, multi-crop leaf-disease diagnosis by continual learning. Team, ENIS, course.
2. **Problem:** crop diseases in Tunisia/Sfax. The farmer needs a quick diagnosis and advice. Olive comes first because Sfax is the olive capital.
3. **Pipeline:** photo → crop selection → EfficientNet-B0 backbone → crop head → diagnosis + Grad-CAM + French advice.
4. **Data and cleaning:**
   - olive dataset: 106 test images had leaked into train;
   - apple: duplicate groups;
   - lesson: check for leakage before trusting accuracy.
5. **Stage 1, olive:** custom CNN 84.3% vs EfficientNet-B0 94.6% on test. Include the confusion matrix and Grad-CAM examples (`results/`).
6. **Catastrophic forgetting:** why adding a crop can destroy the previous one. The fix used here: one head per crop, a shared backbone and frozen BatchNorm.
7. **Metaplasticity (inspiration):** synapses that become harder to change as they become important. Our version: the Fisher importance Ω drives a plasticity factor f = 1 − tanh²(m·Ω). Include a diagram of f against Ω and the m calibration.
8. **Baselines:** naive fine-tuning, EWC, frozen backbone, separate model, all under the same protocol.
9. **Olive → apple results:** the table above plus `results/continual/continual_curves.png`. The key visual is the olive validation curve: naive dips, meta 5% stays flat.
10. **Trade-off plot**, with its honest reading: on test, the differences are within noise.
11. **Stage 3, 5 crops:** the accuracy matrix and per-crop forgetting (from task A).
12. **Limitations:**
    - a single seed;
    - small test sets;
    - lab-style images vs field photos;
    - advice not yet validated by an agronomist;
    - the user picks the crop (it is not detected).
13. **Next steps:**
    - the web app with crop selection;
    - multiple seeds;
    - field photos from Sfax farms;
    - a crop-detection head.
14. **Demo** (if the web app is ready) and **Questions**.

All figures already exist in `results/` and `results/continual/`. Exact numbers are in `results/results_efficientnet_b0.json`, `results/results_custom.json` and `results/results_continual.json`.

## 8. Ordered plan for tonight

1. Confirm the 3 crops with the student and check the Kaggle datasets (slugs, classes, image counts, licence).
2. Write the generic crop data module, the class files and the multi-crop sequential runner. Run the unit tests and a tiny local smoke run.
3. Rebuild the code zip, upload it, run the benchmark on Kaggle, then **Save & Run All**.
4. **While it runs:** draft the presentation from the stage 1–2 material, and fix the two cosmetic plot issues.
5. When the outputs arrive: fill in the stage-3 slides, then commit (don't push) once the student asks.

## 9. Files to ask the student for, as needed

- **Code to extend:** `src/train_continual.py`, `src/multihead.py`, `src/metaplasticity.py`, `src/apple_data.py`, `src/paths.py`, `tests/test_continual.py`, `kaggle/build_continual_zip.py`.
- **Notebook to copy the structure from:** `kaggle/leafscan_continual.ipynb`.
- **Class and advice format:** `config/classes.json`, `config/classes_apple.json`.
- **Numbers for slides:** `results/results_continual.json`, `results/results_efficientnet_b0.json`, `results/results_custom.json`.
- **Figures for slides:** everything in `results/` and `results/continual/`.
