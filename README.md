# Long Wait Fund

A fundraising page that sends help to the pets a model expects to wait longest for a home. Built for the PetFinder.my "AI Fur Good" hackathon on Kaggle.

It has three parts, all on one static page (`docs/index.html`):

- **Sponsor a pet.** Pets are ordered by expected wait. Each funding goal is the expected wait multiplied by a daily care cost.
- **Help for free.** A sponsor pays a small amount for each genuine visit to a long-waiting pet. A small check leaves out scripts.
- **For rescuers.** A profile form gives the expected wait and the profile changes linked to shorter waits. A photo check ranks several photos of one pet.

Every model runs in the visitor's browser. There is no server.

Demo: https://kaitokano-ops.github.io/long-wait-fund/

The pets in the demo are invented, and the payments and the sponsor are simulated. The models are trained on real PetFinder data.

## Models

| Model | Data | Result (5-fold cross-validation) |
|---|---|---|
| Wait model: gradient-boosted trees on 16 form fields | 14,993 listings, PetFinder.my Adoption Prediction | QWK 0.272 (logistic regression 0.147); AUC for "not adopted within 100 days" 0.767 (0.659) |
| Photo score: frozen MobileNetV2 features and ridge regression | 9,912 photos, PetFinder.my Pawpularity Contest | RMSE 18.71 (20.59 for the average score); rank correlation 0.36 |
| Visit check: five-number logistic score | Simulated sessions only | Not tested on real traffic |

## Layout

- `site/` page template and the browser code (`core.js` runs the trees, `photo.js` runs the image network)
- `models/` trained model files that the build inlines into the page
- `docs/` the built page and the image network files (`backbone.json`, `backbone.bin`)
- `training/` scripts and the Kaggle notebook that produce the model files
- `tests/` checks for the page and the browser code
- `build_site.py` puts the page together

## Build and test

```
python3 build_site.py models/model.json models/photo_head.json models/bot_filter.json docs
npm test
```

`npm test` runs the page's scripts against a small stand-in for the browser and checks the visit score on hand-written sessions.

Two more checks need extra files:

- `node tests/test_core.js <model.json>` compares the browser's tree code with XGBoost. It needs the `model_check.json` that `training/train_wait_model.py` writes beside the model.
- `node tests/test_photo.js <folder>` compares the browser's image network with Keras. Run `npm install` and `python3 training/export_backbone.py <folder>` first.

## Training

`training/long-wait-fund-models.ipynb` runs on Kaggle with a CPU in about seven minutes. Attach the two PetFinder competitions as inputs and turn Internet on, so that Keras can fetch the public MobileNetV2 weights. It writes `model.json`, `model_check.json` and `photo_head.json`.

`training/bot_filter.py` fits the visit check on simulated sessions. `training/export_backbone.py` turns the public MobileNetV2 network into the two files the page loads.

## Data

This repository holds no competition data. The model files were trained on data from the two PetFinder.my competitions on Kaggle, which is covered by those competitions' rules.

## Licence

The code in this repository is under the MIT License (see `LICENSE`).

`docs/backbone.bin` and `docs/backbone.json` hold the public MobileNetV2 ImageNet weights that ship with Keras, converted for the browser. They stay under their original terms.
