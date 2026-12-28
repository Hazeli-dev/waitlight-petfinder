# Waitlight — Putting the Longest-Waiting Shelter Pets in the Spotlight

Waitlight puts the longest-waiting shelter pets in the spotlight: a
small, transparent fundraising demo for shelter pets that are most likely
to be passed over — older, larger, shy, or simply waiting longest. A
classical machine-learning model scores each pet's "overlooked risk"
(0–100) **entirely in the browser**: no server, no API keys, no tracking,
and zero inference cost. The whole product is one static HTML file.

Built for the PetFinder.my "AI Fur Good" hackathon on Kaggle.

## Honesty labels (please read first)

- **Sample data** — every pet, shelter, score listing and pledge shown in
  the demo is illustrative sample data, clearly labelled on the page. No
  real listings were copied, and the project is not affiliated with or
  endorsed by any adoption platform.
- **Simulated payment** — the sponsor/pledge flow is a sandbox. It is
  labelled "Simulated payment" at every step. No money moves and no real
  payment is processed.
- The **scoring model is real**: it was trained on the official
  competition starter dataset (14,993 labelled pet profiles) and its
  weights are embedded in `index.html` / `model.json`. The competition
  data itself is **not** redistributed in this repository.

## How it works

1. **Model** — regularised logistic regression with explicit interaction
   and age-bin features predicts `P(AdoptionSpeed >= 3)`, i.e. the
   probability a listed pet is still not adopted after 30 days
   (prevalence 49.7% in the starter data). Cross-validated AUC 0.685,
   well calibrated (ECE 0.009). See `MODEL-CARD.md` for features,
   calibration, fairness checks and limitations.
2. **Demo (`index.html`)** — one self-contained file (no external assets,
   works offline). Browse sample pets with live scores, open
   "Why this score?" for the driving factors, run a simulated sponsor
   pledge, or use the shelter tool: enter a fresh pet profile and get a
   score, factor breakdown, an auto-generated campaign card, a suggested
   sponsorship tier and profile-improvement tips.
3. **Impact calculator** — estimates funds raised vs. running cost per
   1,000 active users, with assumptions shown openly and labelled as
   estimates. Because inference runs client-side and hosting is static,
   the running cost is effectively US$0.

## Repository contents

| File | Purpose |
|---|---|
| `index.html` | The complete demo (single file, offline-capable) |
| `model.json` | Model weights, metrics and cross-check example (embedded verbatim in `index.html`) |
| `train_model.py` | Reproducible training pipeline |
| `notebook-petfinder-model.ipynb` | Executed training notebook |
| `MODEL-CARD.md` | Data, features, metrics, calibration, fairness, limitations |
| `DEPLOY-CHECKLIST.md` | Step-by-step public deploy checklist |

Kaggle notebook (public):
https://www.kaggle.com/code/oxvaeth/second-look-overlooked-shelter-pet-risk-model

Live demo: https://second-look-petfinder.pages.dev/
Walkthrough video: https://youtu.be/vO8NrX5i8yA

## Retraining

The competition starter data is not included. Download `train.csv` (and
optionally `BreedLabels.csv`) from the competition Data tab, place them
under `data/`, then:

```bash
pip install pandas numpy scikit-learn matplotlib
python train_model.py --starter-csv data/train.csv --breed-labels data/BreedLabels.csv
```

This regenerates `model.json` and `MODEL-CARD.md`. The demo embeds the
same weights; keep the embedded copy in `index.html` in sync with
`model.json` before publishing.

## Limitations

- AUC 0.685 is useful triage, not a verdict on any individual pet.
- The starter data is historical; shelter conditions today may differ.
- Some features (photo count, description length) partly reflect listing
  effort, so a high score can also mean "this profile needs work" — the
  shelter tool turns that into improvement suggestions.
- No partner shelter yet: impact figures are labelled projections, not
  measured results.

## Sample photo credits

The 12 sample-pet photos embedded in `index.html` are illustrative only
(sample data, cropped and resized from the originals). Sources and licences,
verified 28 Dec 2026:

| Pet | Author | Licence | Source |
|---|---|---|---|
| Mochi | Tamas Gervai | Pexels License | https://www.pexels.com/photo/old-cat-25309854/ |
| Sasa | Roy Tanck | CC0 1.0 | https://commons.wikimedia.org/wiki/File:Cat_portrait_(1723636370444).jpg |
| Luna | AdinaVoicu | CC0 1.0 | https://commons.wikimedia.org/wiki/File:Tabby_cat_with_blue_eyes-3336579.jpg |
| Pipit | © Marie-Lan Nguyen / Wikimedia Commons | CC BY 2.5 (https://creativecommons.org/licenses/by/2.5/) | https://commons.wikimedia.org/wiki/File:Golden_tabby_and_white_kitten_n02.jpg |
| Nina | Sebastian Kasten / Wikimedia Commons | CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/) | https://commons.wikimedia.org/wiki/File:Bauernkatze.jpg |
| Ayu | jasminerebecca42 | CC0 1.0 | https://commons.wikimedia.org/wiki/File:White_cat_(26642958043).jpg |
| Bimo | Muldoonsamuel | CC0 1.0 | https://commons.wikimedia.org/wiki/File:A_Labrador_Retriever_in_Aurora,_Colorado.jpg |
| Rocky | Schapenlover | Public domain | https://commons.wikimedia.org/wiki/File:Mixed-breed_dog_black_lying.jpg |
| Koko | 玄史生 | CC0 1.0 | https://commons.wikimedia.org/wiki/File:Old_Dog_Lying_in_Front_of_Gangxi_St._Post_Office,_Keelung_20150316.jpg |
| Damar | Brett Burton | Public domain | https://commons.wikimedia.org/wiki/File:Male_German_Shepherd_Dog.jpg |
| Toro | Jacktd / Wikimedia Commons | CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/) | https://commons.wikimedia.org/wiki/File:Labrador_Lina.jpg |
| Gembul | Pharaoh Hound / Wikimedia Commons | CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/) | https://commons.wikimedia.org/wiki/File:Golden_Retriever_Sammy.jpg |

CC BY / CC BY-SA photos were cropped and resized; adapted photos remain
under their respective licences. Code licence (MIT) does not cover the photos.

## Licence

Code in this repository is released under the MIT Licence (see
`LICENSE`). Documentation text is intended to be shared under
CC BY 4.0. Brand assets of the authors are not part of the code licence;
the logo in the demo is a neutral inline mark drawn for this project.
