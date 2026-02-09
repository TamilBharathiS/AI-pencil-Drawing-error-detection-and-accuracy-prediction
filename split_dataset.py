import os
import random
import shutil

ROOT = "dataset"   # your current dataset
OUTPUT = "dataset_split"

SPLIT = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}

random.seed(42)

def split_class(class_name):
    src = os.path.join(ROOT, class_name)
    samples = os.listdir(src)
    random.shuffle(samples)

    n = len(samples)
    train_end = int(n * SPLIT["train"])
    val_end = train_end + int(n * SPLIT["val"])

    splits = {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:]
    }

    for split, items in splits.items():
        dst = os.path.join(OUTPUT, split, class_name)
        os.makedirs(dst, exist_ok=True)

        for item in items:
            shutil.copytree(
                os.path.join(src, item),
                os.path.join(dst, item),
                dirs_exist_ok=True
            )

for cls in ["similar", "dissimilar"]:
    split_class(cls)

print("✅ Dataset split completed (80-10-10)")
