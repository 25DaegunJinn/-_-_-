from io import BytesIO
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image
import pyarrow.parquet as pq
from tqdm import tqdm

print("Downloading dataset shards (~2.69 GB)...", flush=True)
repo_dir = Path(snapshot_download(
    repo_id="Bingsu/Gameplay_Images",
    repo_type="dataset",
    allow_patterns=["data/*.parquet"],
    max_workers=4,
))
parquet_files = sorted((repo_dir / "data").glob("*.parquet"))
if not parquet_files:
    raise FileNotFoundError(f"No parquet shards found in {repo_dir / 'data'}")

print(f"Downloaded {len(parquet_files)} shards. Processing images...", flush=True)
total_examples = sum(pq.ParquetFile(path).metadata.num_rows for path in parquet_files)

W, H = 128, 72       # 처음엔 64x36으로 빠르게 테스트 추천
output_dir = Path(__file__).resolve().parent / "data"
output_dir.mkdir(parents=True, exist_ok=True)
x_tmp = output_dir / "x.bin.tmp"
y_tmp = output_dir / "y.bin.tmp"
labels = []
num_examples = 0

with x_tmp.open("wb") as x_file, y_tmp.open("wb") as y_file:
    with tqdm(total=total_examples, desc="Images", unit="img") as progress:
        num_examples = 0
        for path in parquet_files:
            parquet_file = pq.ParquetFile(path)
            for batch in parquet_file.iter_batches(
                batch_size=16,
                columns=["image", "label"],
                use_threads=False,
            ):
                for ex in batch.to_pylist():
                    image_data = ex["image"]
                    image_source = (
                        BytesIO(image_data["bytes"])
                        if image_data["bytes"] is not None
                        else image_data["path"]
                    )
                    with Image.open(image_source) as source:
                        img = source.convert("RGB").resize((W, H))
                    pixels = np.asarray(img).transpose(2, 0, 1)  # (H,W,C) -> (C,H,W)
                    label = int(ex["label"])
                    pixels.tofile(x_file)
                    y_file.write(bytes([label]))
                    labels.append(label)
                    num_examples += 1
                    progress.update(1)

x_tmp.replace(output_dir / "x.bin")
y_tmp.replace(output_dir / "y.bin")
print((num_examples, 3, H, W), np.bincount(labels), flush=True)