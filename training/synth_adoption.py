# Made-up pet profiles in the column layout of the PetFinder.my Adoption Prediction train.csv.
# Only for checking that the notebook and the site run; the real file is read on Kaggle.
import sys
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
t = rng.choice([1, 2], n, p=[0.54, 0.46])
age = np.minimum(rng.gamma(1.2, 9, n).astype(int), 180)
breed = np.where(t == 1, rng.choice([307, 141, 205, 179, 109], n, p=[0.7, 0.1, 0.08, 0.07, 0.05]),
                 rng.choice([266, 265, 264, 299, 292], n, p=[0.7, 0.12, 0.08, 0.06, 0.04]))
photos = rng.poisson(3.5, n)
words = rng.gamma(1.5, 40, n).astype(int)
vacc, dew, ster = (rng.choice([1, 2, 3], n, p=[0.4, 0.48, 0.12]) for _ in range(3))
health = rng.choice([1, 2, 3], n, p=[0.96, 0.035, 0.005])
qty = np.where(rng.random(n) < 0.8, 1, rng.integers(2, 8, n))
fee = np.where(rng.random(n) < 0.84, 0, rng.choice([20, 50, 100, 200, 400], n))
size = rng.choice([1, 2, 3, 4], n, p=[0.23, 0.69, 0.08, 0.0])
fur = rng.choice([1, 2, 3], n, p=[0.59, 0.36, 0.05])
gender = rng.choice([1, 2, 3], n, p=[0.37, 0.48, 0.15])
names = np.where(rng.random(n) < 0.9, rng.choice(["Milo", "Luna", "Coco", "Bobby", "Kiki", "Tiger", "Snowy", "Lucky"], n), "")
slow = 0.04 * age - 0.18 * np.minimum(photos, 8) - 0.004 * np.minimum(words, 150) + 0.5 * (breed == 307) + 0.3 * (t == 1) \
    + 0.6 * (health > 1) + 0.25 * (ster == 1) + 0.002 * fee + 0.15 * (qty > 1) + rng.logistic(0, 1.3, n)
speed = np.digitize(slow, [-3.2, -0.9, 0.4, 1.4])
df = pd.DataFrame({"Type": t, "Name": names, "Age": age, "Breed1": breed, "Breed2": 0, "Gender": gender, "Color1": rng.integers(1, 8, n),
                   "Color2": 0, "Color3": 0, "MaturitySize": size, "FurLength": fur, "Vaccinated": vacc, "Dewormed": dew, "Sterilized": ster,
                   "Health": health, "Quantity": qty, "Fee": fee, "State": rng.choice([41326, 41401, 41330], n), "RescuerID": "r",
                   "VideoAmt": (rng.random(n) < 0.04).astype(int), "Description": [" ".join(["word"] * w) for w in words],
                   "PetID": [f"p{i:05d}" for i in range(n)], "PhotoAmt": photos.astype(float), "AdoptionSpeed": speed})
df.to_csv(sys.argv[1], index=False)
print(df.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3).to_dict())
