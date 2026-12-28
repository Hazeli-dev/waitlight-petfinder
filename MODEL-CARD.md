# Model Card — Second Look overlooked-risk model v2.0.0

## What it predicts

`P(AdoptionSpeed >= 3)` — AdoptionSpeed 3 = adopted in 31-90 days, 4 = not adopted after 100 days; label = not adopted within 30 days. The product uses it as an
*Overlooked score* (`round(100 × p)`) to decide which animals to lift
into sponsorship campaigns first: a triage aid for giving animals
**more** attention, never less care.

Trained 2026-12-28 on the official PetFinder Adoption
Prediction starter data (train.csv, 14,993 labelled
profiles). Competition context (official, verified after joining as
solo participant, 327 teams at join): PetFinder.my AI Fur
Good, total prize US$100,000, writeup max 2,500 words (max 5 writeups
per team), final deadline 28 Feb 2027 23:59 UTC.

## Data and target

- AdoptionSpeed distribution: {0: 410, 1: 3090, 2: 4037, 3: 3259, 4: 4197}
  (0 same day, 1 = 1-7d, 2 = 8-30d, 3 = 31-90d, 4 = not adopted after
  100d). Label `long_stay = AdoptionSpeed >= 3` = not adopted within
  30 days; prevalence **0.497**.
- Sensitivity: with the stricter target AdoptionSpeed == 4
  (prevalence 0.280) the same model reaches CV AUC
  0.7411 — the very slowest animals are easier to spot.
- Not features: PetID, RescuerID, Name, State (StateLabels.csv not
  available; State used only for group analysis in the notebook),
  and intake_type, which does not exist in the starter data.
- Colour mapping uses the competition codebook (1 Black, 2 Brown =
  dark; 3 Golden, 4 Yellow, 5 Cream, 7 White = light; 6 Gray = mixed;
  two colours dark+light = mixed). **ColorLabels.csv was not available
  in the workspace**, so this mapping awaits label-file verification.
- Breed names come from the official BreedLabels.csv (307 breeds);
  breed identity itself is not a model feature, only mixed_breed
  (Breed2 != 0 or Breed1 = Mixed Breed).
- All features are known at listing time; no outcome leakage. Photo
  count, video, fee and description length are listing-effort signals
  a shelter controls — the model partly scores profile quality, which
  the product should present as actionable advice, not fate.

## Form fields (exact)

| Field | Type | Values / notes |
|---|---|---|
| `species` | enum | dog, cat |
| `age_months` | number | age in months (starter Age); capped at 240 in the model |
| `size` | enum | small, medium, large |
| `sex_neutered` | enum | neutered_male, spayed_female, intact_male, intact_female, unknown |
| `coat` | enum | dark, light, mixed |
| `health_needs` | enum | 0, 1, 2 |
| `mixed_breed` | enum | 0, 1 |
| `fur_length` | enum | short, medium, long |
| `vaccinated` | enum | yes, no, not_sure |
| `dewormed` | enum | yes, no, not_sure |
| `quantity` | integer | number of pets in the listing |
| `fee` | number | adoption fee (RM) |
| `photo_amt` | integer |  |
| `video_amt` | integer |  |
| `description_words` | integer | word count of the listing description |

Reference levels (coefficient 0): dog, small, neutered_male, dark
coat, health_needs 0, purebred, short fur, vaccinated yes, dewormed
yes, age bin 1to2y.

## Model choice

Regularised logistic regression (C=1.0, numeric scaler inside the CV
pipeline) plus explicit interaction/age-bin terms, all computable
exactly in the browser. Main-effects-only logistic CV AUC
0.6588; HistGradientBoosting on base fields
0.6918; shipped logistic + interactions
0.6848 — within 0.0070
AUC of the GBM, so no tree ensemble ships and per-factor explanations
stay exact. (The earlier Austin-trained v1 model, now a transfer
appendix, reached CV AUC 0.7265 on its own >30-day shelter-stay
target; targets and populations differ, so AUCs are not comparable.)

## Metrics (5-fold stratified CV, seed 42; holdout 20% stratified)

| Model | AUC | Log-loss | Brier |
|---|---|---|---|
| Majority baseline | 0.5000 | 0.6931 | 0.2500 |
| Age + species rule | 0.6166 ± 0.0100 | 0.6778 | 0.2423 |
| Logistic, main effects only | 0.6588 ± 0.0125 | 0.6542 | 0.2310 |
| **Logistic + interactions (shipped)** | **0.6848 ± 0.0114** | **0.6402** | **0.2244** |
| HistGradientBoosting (base fields) | 0.6918 ± 0.0122 | 0.6348 | 0.2221 |

Holdout (n=2,999): logistic AUC 0.6950,
log-loss 0.6347; GBM AUC
0.7030, log-loss 0.6276.
No temporal split is possible (starter data has no listing dates);
the stratified holdout + CV are the honest substitutes, stated as such.

Triage view (out-of-fold): top-scored decile precision
77.5%, recall 15.6%
of all long stays (1.56× base rate).
Score percentiles (out-of-fold): median 48,
p75 61, p90 74, p95 79,
p99 86.

## Calibration (out-of-fold)

ECE 0.0087; slope 0.960, intercept
-0.001 (ideal 1 / 0).

| Bin n | Mean predicted | Observed rate |
|---|---|---|
| 1,500 | 0.238 | 0.246 |
| 1,499 | 0.323 | 0.325 |
| 1,499 | 0.373 | 0.367 |
| 1,499 | 0.416 | 0.416 |
| 1,500 | 0.460 | 0.444 |
| 1,499 | 0.508 | 0.526 |
| 1,499 | 0.557 | 0.558 |
| 1,499 | 0.614 | 0.618 |
| 1,499 | 0.687 | 0.698 |
| 1,500 | 0.797 | 0.775 |

## Fairness / error analysis (out-of-fold)

| Grouping | Level | n | Prevalence | Mean score | AUC | Brier |
|---|---|---|---|---|---|---|
| species | cat | 6,861 | 0.451 | 0.451 | 0.668 | 0.2270 |
| species | dog | 8,132 | 0.537 | 0.537 | 0.689 | 0.2222 |
| age_group | <1y | 12,211 | 0.474 | 0.472 | 0.672 | 0.2272 |
| age_group | 1-3y | 1,824 | 0.621 | 0.622 | 0.704 | 0.2065 |
| age_group | 3-7y | 817 | 0.550 | 0.579 | 0.693 | 0.2226 |
| age_group | 7y+ | 141 | 0.596 | 0.590 | 0.684 | 0.2207 |
| size | large | 1,293 | 0.480 | 0.480 | 0.681 | 0.2256 |
| size | medium | 10,305 | 0.518 | 0.517 | 0.691 | 0.2226 |
| size | small | 3,395 | 0.442 | 0.443 | 0.651 | 0.2293 |

## Coefficients

Intercept -0.9148. Numeric terms (log1p, standardised):

| Term | Mean | Std | Coefficient |
|---|---|---|---|
| `age_months_log1p` | 1.7850 | 1.0201 | +0.4353 |
| `fee_log1p` | 0.6793 | 1.6541 | +0.0714 |
| `quantity_log1p` | 0.8621 | 0.3558 | +0.1403 |
| `photo_amt_log1p` | 1.4040 | 0.5885 | +0.0073 |
| `description_words_log1p` | 3.6884 | 1.0450 | -0.0938 |

| Base dummy | Coefficient |
|---|---|
| `species_cat` | +0.9953 |
| `size_medium` | +0.3993 |
| `size_large` | +0.0353 |
| `sex_spayed_female` | +0.3473 |
| `sex_intact_male` | -0.4627 |
| `sex_intact_female` | -0.0889 |
| `sex_unknown` | -0.0211 |
| `coat_light` | -0.1901 |
| `coat_mixed` | -0.0173 |
| `health_needs_1` | +0.3511 |
| `health_needs_2` | +0.7530 |
| `mixed_breed` | +1.3820 |
| `fur_medium` | -0.2174 |
| `fur_long` | -0.6911 |
| `vaccinated_no` | -0.1952 |
| `vaccinated_not_sure` | -0.0329 |
| `dewormed_no` | +0.0323 |
| `dewormed_not_sure` | +0.0276 |
| `no_photo` | +0.6410 |
| `has_video` | +0.0082 |
| `fee_free` | -0.0419 |
| `litter` | +0.0666 |
| `desc_short` | -0.0482 |

| Interaction / age-bin term | Coefficient |
|---|---|
| `cat_x_medium` | -0.0472 |
| `cat_x_large` | +0.1563 |
| `cat_x_age` | +0.1477 |
| `medium_x_age` | +0.3325 |
| `large_x_age` | +0.3443 |
| `cat_x_health_needs_1` | +0.0576 |
| `cat_x_health_needs_2` | +0.6297 |
| `cat_x_spayed_female` | -0.3322 |
| `cat_x_intact_male` | +0.1424 |
| `cat_x_intact_female` | -0.1249 |
| `cat_x_unknown` | -0.0159 |
| `agebin_lt2mo` | +0.2175 |
| `cat_x_agebin_lt2mo` | +0.2127 |
| `agebin_2to6mo` | +0.2317 |
| `cat_x_agebin_2to6mo` | +0.1091 |
| `agebin_6to12mo` | +0.3436 |
| `cat_x_agebin_6to12mo` | +0.0836 |
| `agebin_2to5y` | -0.3538 |
| `cat_x_agebin_2to5y` | -0.1976 |
| `agebin_5yplus` | -0.7474 |
| `cat_x_agebin_5yplus` | -0.7295 |
| `cat_x_no_photo` | +0.5439 |
| `cat_x_vaccinated_no` | +0.0802 |
| `cat_x_fur_long` | -0.1512 |
| `cat_x_mixed_breed` | -1.5252 |
| `young_x_no_photo` | +0.3281 |

## Using model.json in the browser (exact formula)

Derived dummies: `no_photo = photo_amt==0`, `has_video = video_amt>0`,
`fee_free = fee==0`, `litter = quantity>1`,
`desc_short = description_words<10`. Age bins in months
`[0,2,6,12,24,60,∞)` → `lt2mo, 2to6mo, 6to12mo, 1to2y (reference),
2to5y, 5yplus`. `age_c = log1p(age_months) - log1p(12)`.

```js
function buildFeatures(inp) {
  const f = {};
  const cat = inp.species === 'cat' ? 1 : 0;
  const age_c = Math.log1p(Math.min(inp.age_months, 240)) - Math.log1p(12);
  f.age_months_log1p = Math.log1p(Math.min(inp.age_months, 240));
  f.fee_log1p = Math.log1p(Math.max(inp.fee, 0));
  f.quantity_log1p = Math.log1p(Math.max(inp.quantity, 1));
  f.photo_amt_log1p = Math.log1p(Math.max(inp.photo_amt, 0));
  f.description_words_log1p = Math.log1p(Math.max(inp.description_words, 0));
  f.species_cat = cat;
  f.size_medium = inp.size === 'medium' ? 1 : 0;
  f.size_large = inp.size === 'large' ? 1 : 0;
  for (const s of ['spayed_female','intact_male','intact_female','unknown'])
    f['sex_' + s] = inp.sex_neutered === s ? 1 : 0;
  f.coat_light = inp.coat === 'light' ? 1 : 0;
  f.coat_mixed = inp.coat === 'mixed' ? 1 : 0;
  f.health_needs_1 = inp.health_needs === 1 ? 1 : 0;
  f.health_needs_2 = inp.health_needs === 2 ? 1 : 0;
  f.mixed_breed = inp.mixed_breed ? 1 : 0;
  f.fur_medium = inp.fur_length === 'medium' ? 1 : 0;
  f.fur_long = inp.fur_length === 'long' ? 1 : 0;
  for (const n of ['vaccinated','dewormed']) {
    f[n + '_no'] = inp[n] === 'no' ? 1 : 0;
    f[n + '_not_sure'] = inp[n] === 'not_sure' ? 1 : 0;
  }
  f.no_photo = inp.photo_amt === 0 ? 1 : 0;
  f.has_video = inp.video_amt > 0 ? 1 : 0;
  f.fee_free = inp.fee === 0 ? 1 : 0;
  f.litter = inp.quantity > 1 ? 1 : 0;
  f.desc_short = inp.description_words < 10 ? 1 : 0;
  f.cat_x_medium = cat * f.size_medium;
  f.cat_x_large = cat * f.size_large;
  f.cat_x_age = cat * age_c;
  f.medium_x_age = f.size_medium * age_c;
  f.large_x_age = f.size_large * age_c;
  f.cat_x_health_needs_1 = cat * f.health_needs_1;
  f.cat_x_health_needs_2 = cat * f.health_needs_2;
  for (const s of ['spayed_female','intact_male','intact_female','unknown'])
    f['cat_x_' + s] = cat * f['sex_' + s];
  const edges = [2, 6, 12, 24, 60];
  const labels = ['lt2mo','2to6mo','6to12mo','1to2y','2to5y','5yplus'];
  let bin = '5yplus';
  for (let i = 0; i < edges.length; i++)
    if (inp.age_months < edges[i]) { bin = labels[i]; break; }
  if (bin !== '1to2y') {
    f['agebin_' + bin] = 1;
    f['cat_x_agebin_' + bin] = cat;
  }
  f.cat_x_no_photo = cat * f.no_photo;
  f.cat_x_vaccinated_no = cat * f.vaccinated_no;
  f.cat_x_fur_long = cat * f.fur_long;
  f.cat_x_mixed_breed = cat * f.mixed_breed;
  f.young_x_no_photo = (inp.age_months < 6 ? 1 : 0) * f.no_photo;
  return f;
}

function predict(model, input) {
  const f = buildFeatures(input);
  let z = model.intercept;
  for (const [k, t] of Object.entries(model.numeric_terms))
    z += t.coef * ((f[k] - t.mean) / t.std);
  for (const [k, v] of Object.entries(model.coefficients)) z += v * (f[k] || 0);
  for (const [k, v] of Object.entries(model.interactions)) z += v * (f[k] || 0);
  const p = 1 / (1 + Math.exp(-z));
  return { probability: p, score: Math.round(100 * p) };
}
```

Cross-check: input `{"species": "dog", "age_months": 96, "size": "large", "sex_neutered": "neutered_male", "coat": "mixed", "health_needs": 2, "mixed_breed": 1, "fur_length": "medium", "vaccinated": "yes", "dewormed": "yes", "quantity": 1, "fee": 0, "photo_amt": 2, "video_amt": 0, "description_words": 40}` must give
p = 0.882031 (score
88), stored in `model.json`
under `example`.

## Limitations

- Starter data is historical PetFinder.my listings (2019-era
  competition data); current shelter conditions may differ.
- Colour-code mapping awaits ColorLabels.csv verification; State has
  no labels and is not a feature.
- AdoptionSpeed is a binned outcome; >=3 mixes 31-90 days with
  never-adopted. The ==4 sensitivity is reported above.
- Listing-effort features (photos, description) mean the score partly
  reflects profile quality; present it as actionable, not destiny.
- No dates in starter data: no temporal validation possible.
- AUC ≈ 0.68 is triage, not a verdict on an
  individual animal.

## Retraining

```bash
python train_model.py --starter-csv data/train.csv \
    --breed-labels data/BreedLabels.csv
python train_model.py --austin   # v1 Austin transfer-appendix model
```
