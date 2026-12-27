# Usage: python3 build_site.py models/model.json models/photo_head.json models/bot_filter.json docs
# Builds the static site into a folder: index.html (wait model, photo head, visit filter and demo pets inlined),
# The folder must already hold the photo network files (training/export_backbone.py writes them), which load (with TensorFlow.js from a public CDN) only when someone scores a photo.
import json
import sys
import numpy as np

model_path, photo_path, bot_path, out_dir = sys.argv[1:5]
here = __file__.rsplit("/", 1)[0]
rng = np.random.default_rng(3)
names = ["Milo", "Luna", "Coco", "Bobby", "Kiki", "Tiger", "Snowy", "Lucky", "Mochi", "Oreo", "Ginger", "Shadow"]
pets = []
for i, n in enumerate(names):
    t = int(rng.choice([1, 2]))
    pets.append({"id": f"d{i}", "name": n, "type": t, "age": int(rng.choice([2, 4, 8, 14, 30, 60, 96])), "gender": int(rng.choice([1, 2])),
                 "size": int(rng.choice([1, 2, 3])), "fur": int(rng.choice([1, 2])), "vaccinated": int(rng.choice([1, 2])),
                 "dewormed": int(rng.choice([1, 2])), "sterilized": int(rng.choice([1, 2])), "health": int(rng.choice([1, 1, 1, 2])),
                 "quantity": 1, "fee": 0, "photos": int(rng.integers(0, 7)), "videos": 0, "desc_words": int(rng.integers(5, 120)),
                 "has_name": 1, "breed": "common" if rng.random() < 0.75 else "specific", "seed": int(rng.choice([0, 10, 25, 40, 75]))})
html = open(here + "/site/index.template.html").read()
for mark, text in [("/*CORE*/", open(here + "/site/core.js").read()), ("/*PHOTOJS*/", open(here + "/site/photo.js").read()),
                   ("/*MODEL*/", open(model_path).read().strip()), ("/*PHOTO*/", open(photo_path).read().strip()),
                   ("/*BOT*/", open(bot_path).read().strip()), ("/*PETS*/", json.dumps(pets))]:
    assert html.count(mark) == 1, mark
    html = html.replace(mark, text)
open(out_dir + "/index.html", "w").write(html)
print("wrote", out_dir, "index.html", round(len(html) / 1024), "KB")
