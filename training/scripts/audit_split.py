"""Audit v1 and build an independent v2 split, without touching the original CSVs."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.leakage import (SPLITS, BANDS, ROWS, THRESHOLD, NGRAM, MIN_SENTENCE,
                                  components, cached_pairs, audit)
from src.datasets.robust_split import assign, materialize
from src.datasets.splitting import check_overlap
from src.eval.baselines import fit_baseline, inputs
from src.eval.metrics import classification_metrics, plot_matrix


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def distribution(splits):
    result = {}
    for split, frame in splits.items():
        words = frame.clean_text.str.split().str.len()
        result[split] = {"samples": len(frame), "groups": frame.group_id.nunique(),
                         "labels": frame.label.value_counts().to_dict(),
                         "real_fraction": float(frame.label.mean()),
                         "median_words_by_label": words.groupby(frame.label).median().to_dict(),
                         "p95_words": float(words.quantile(0.95))}
    return result


def compare(old, new, seed, output):
    summary = []
    common = old["val"].index.intersection(new["val"].index)
    for mode, parts in [("before", old), ("after", new)]:
        train, val = parts["train"], parts["val"]
        for variant in ("M0", "M1"):
            dest = output / mode / variant
            dest.mkdir(parents=True, exist_ok=True)
            model = fit_baseline(variant, train, seed)
            probs = model.predict_proba(inputs(variant, val))
            pred = pd.Series(probs.argmax(1), index=val.index)
            scores = classification_metrics(val.label, pred)
            if len(common):
                scores["common_val"] = classification_metrics(val.label.loc[common], pred.loc[common])
            if variant == "M0":
                scores["threshold"] = float(model.tree_.threshold[0])
            else:
                coef = model[-1].coef_[0]
                terms = model[0].get_feature_names_out()
                rank = np.argsort(coef)
                selected = np.r_[rank[:40], rank[::-1][:40]]
                pd.DataFrame({"feature": terms[selected], "coefficient": coef[selected],
                              "toward": np.where(coef[selected] > 0, "Real", "Fake")}).to_csv(
                                  dest / "top_features.csv", index=False, encoding="utf-8-sig")
            dump(dest / "metrics.json", scores)
            plot_matrix(scores["confusion_matrix"], variant, f"{mode} / val",
                        dest / "confusion_matrix.png")
            rows = val[["text", "label", "group_id"]].copy()
            rows["prediction"] = pred
            rows["p_real"] = probs[:, 1]
            rows["common_val"] = rows.index.isin(common)
            rows.to_csv(dest / "predictions.csv", index=False, encoding="utf-8-sig")
            item = {"split": mode, "model": variant, "train_size": len(train),
                    **{k: v for k, v in scores.items() if isinstance(v, (int, float))},
                    "errors": int((pred != val.label).sum()), "common_samples": len(common),
                    "common_macro_f1": scores.get("common_val", {}).get("macro_f1")}
            print(item, flush=True)
            summary.append(item)
    pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    seed = cfg["seed"]
    source = ROOT / cfg["processed_dir"]
    dest = ROOT / "data/processed/robust_v2"
    if source.resolve() == dest.resolve():
        parser.error("Pass the original configuration")
    output = ROOT / "outputs/leakage_audit"
    output.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    old = {}
    offset = 0
    for name in SPLITS:
        part = pd.read_csv(source / f"{name}.csv", keep_default_na=False)
        part.index = range(offset, offset+len(part))
        old[name] = part
        offset += len(part)
    frame = pd.concat(old.values())
    original = np.repeat(SPLITS, [len(old[k]) for k in SPLITS])
    pairs, candidates = cached_pairs(frame, seed, source / ".audit")
    groups = components(frame, pairs)
    membership = assign(frame, groups, seed)
    new = materialize(frame, groups, membership, seed)
    check_overlap(new)
    after = audit(frame, membership, pairs)
    if any(any(values.values()) for values in after.values()):
        raise ValueError("Cross-split match found")
    if sorted(pd.concat(new.values()).index) != list(range(len(frame))):
        raise ValueError("Lost or duplicated rows")
    sizes = pd.crosstab(groups, frame.label)
    sizes["samples"] = sizes.sum(axis=1)
    sizes.sort_values("samples", ascending=False).to_csv(output / "components.csv", index_label="root")
    near = pd.DataFrame(pairs, columns=["left", "right", "jaccard"])
    near.to_csv(output / "near_pairs.csv", index=False)
    pd.DataFrame({"original": original, "new": membership, "component": groups,
                  "original_row": np.concatenate([np.arange(len(old[s])) for s in SPLITS])}
                 ).to_csv(output / "mapping.csv", index_label="index")
    report = {"seed": seed, "samples": len(frame), "components": len(sizes),
              "largest": int(sizes.samples.max()), "mixed_label_groups": int((sizes[[0,1]] > 0).all(axis=1).sum()),
              "min_sentence_words": MIN_SENTENCE, "ngram": NGRAM, "bands": BANDS,
              "rows_per_band": ROWS, "threshold": THRESHOLD, "candidates": candidates,
              "verified_pairs": len(pairs), "before": audit(frame, original, pairs),
              "after": after, "original": distribution(old), "robust": distribution(new)}
    dump(output / "audit.json", report)
    dump(dest / "audit.json", report)
    for name, part in new.items():
        part.to_csv(dest / f"{name}.csv", index=False)
    if (source / "tokenizer").is_dir():
        for asset in ("vocab.txt", "bpe.codes"):
            (dest / "tokenizer").mkdir(exist_ok=True)
            shutil.copyfile(source / "tokenizer" / asset, dest / "tokenizer" / asset)
    print(json.dumps(report), flush=True)
    compare(old, new, seed, output)


if __name__ == "__main__":
    main()
