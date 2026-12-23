
import json
import random
import zipfile
import io
from pathlib import Path
from PIL import Image

ROOT = Path(r"D:\YOLOv8")
ZIP_PATH = Path.home() / "Downloads" / "archive (1).zip"
OUT = ROOT / "burrs_dataset"

random.seed(42)

for part in [
    "images/train",
    "images/val",
    "labels/train",
    "labels/val",
]:
    (OUT / part).mkdir(parents=True, exist_ok=True)

val_ids = set(random.sample(range(1, 51), 10))
counts = {"train": 0, "val": 0}
objects = 0

with zipfile.ZipFile(ZIP_PATH, "r") as z:
    for i in range(1, 51):
        image_name = f"data/image/{i}.jpeg"
        json_name = f"data/jason/{i}.json"

        image_bytes = z.read(image_name)
        annotation = json.loads(
            z.read(json_name).decode("utf-8")
        )

        split = "val" if i in val_ids else "train"

        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            img.convert("RGB").save(
                OUT / "images" / split / f"{i}.jpg"
            )

        lines = []

        for item in annotation.get("annotations", []):
            segmentation = item.get("segmentation", [])

            if not isinstance(segmentation, list):
                continue

            for polygon in segmentation:
                if not isinstance(polygon, list):
                    continue
                if len(polygon) < 6 or len(polygon) % 2:
                    continue

                coords = []
                for j, value in enumerate(polygon):
                    limit = width if j % 2 == 0 else height
                    coords.append(
                        max(0.0, min(1.0, float(value) / limit))
                    )

                lines.append(
                    "0 " + " ".join(f"{v:.6f}" for v in coords)
                )
                objects += 1

        label_path = OUT / "labels" / split / f"{i}.txt"
        label_path.write_text(
            "\n".join(lines), encoding="utf-8"
        )
        counts[split] += 1

(OUT / "data.yaml").write_text(
    "path: D:/YOLOv8/burrs_dataset\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: burrs\n",
    encoding="utf-8",
)

print("Подготовка завершена.")
print("Изображений для обучения:", counts["train"])
print("Изображений для проверки:", counts["val"])
print("Полигонов записано:", objects)
print("Папка датасета:", OUT)
