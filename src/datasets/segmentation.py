import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

from tqdm import tqdm


def segment(text):
    from underthesea import word_tokenize
    return word_tokenize(text, format="text")


def _batch(texts):
    return [segment(text) for text in texts]


def segment_all(texts, cache_dir, workers=1, batch_size=256):
    """Cache by batch content and segmenter version, preserving input order."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "v1:" + version("underthesea")
    paths, pending = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        key = hashlib.sha256((tag + json.dumps(batch, ensure_ascii=False)).encode())
        path = cache_dir / (key.hexdigest() + ".json")
        paths.append(path)
        if not path.exists():
            pending.append((path, batch))

    with tqdm(total=len(paths), initial=len(paths)-len(pending), desc="Segment", unit="batch") as bar:
        if pending:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(_batch, batch) for _, batch in pending]
                for (path, batch), job in zip(pending, jobs):
                    values = job.result()
                    if not all(value.strip() for value in values):
                        raise ValueError(f"Empty segmentation in {path.name}")
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(values, ensure_ascii=False), encoding="utf8")
                    temp.replace(path)
                    bar.update()
    return [s for path in paths for s in json.loads(path.read_text(encoding="utf8"))]
