"""Recompute official validation results without reading the test split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["M2", "M3", "M4", "M5", "M6"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def score(y, pred, weights=None):
    return f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0,
                    sample_weight=weights)


def style(frame):
    t = frame.clean_text
    return pd.DataFrame({"words": t.str.count(r"\S+"), "chars": t.str.len(),
                         "numbers": t.str.count(r"\d"), "uppercase": t.map(lambda s: sum(c.isupper() for c in s)),
                         **{c: t.str.count("[" + c + "]") for c in ".,!?;:%()/–-"} })


def bootstrap(frame, draws=3000):
    """Paired resampling of whole components. Positive delta favors M2."""
    groups, ids = np.unique(frame.group_id, return_inverse=True)
    matrices = np.zeros((len(groups), 2, 4), dtype=int)
    for j, name in enumerate(["M2", "M6"]):
        np.add.at(matrices[:, j], (ids, (2*frame.label+frame[name]).to_numpy()), 1)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(draws):
        sample = matrices[rng.integers(len(groups), size=len(groups))].sum(0)
        a, b, c, d = sample.T
        f = a/(2*a+b+c) + d/(2*d+b+c)
        deltas.append(float(100*(f[0]-f[1])))
    return np.percentile(deltas, [2.5, 50, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT/"DACN_Official_Results")
    source = parser.parse_args().source
    ckpt = source/"checkpoints/robust_v2"
    val = source/"evaluation/robust_v2/full/val"
    dest = ROOT/"outputs/robustness"
    dest.mkdir(exist_ok=True, parents=True)
    data = ROOT/"data/processed/robust_v2"
    for file, expected in read(ckpt/"study/manifest.json")["sha256"].items():
        with (data/file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Data mismatch: {file}")
    df = pd.read_csv(data/"val.csv", keep_default_na=False)
    train = pd.read_csv(data/"train.csv", keep_default_na=False)
    if set(train.group_id) & set(df.group_id):
        raise ValueError("Group overlap")
    sizes = df.groupby("group_id").label.transform("size")
    lengths = df.clean_text.str.count(r"\S+")
    counts = pd.crosstab(lengths, df.label)
    # Equal total weight per class at each whitespace length, keeping common support.
    balanced = counts.min(axis=1).to_numpy()[:, None] / counts.clip(lower=1).to_numpy()
    weight = balanced[counts.index.get_indexer(lengths), df.label.to_numpy()]
    rows = []
    for name in MODELS:
        folder = ckpt if name == "M6" else ckpt/name
        receipt = read(folder/"completed.json")
        history = read(folder/"history.json")
        best = max(history, key=lambda x: x["validation"]["macro_f1"])
        for kind, filename in [("best","best_model.pt"), ("last","last_checkpoint.pt")]:
            if (folder/filename).stat().st_size != receipt[kind]:
                raise ValueError(f"Size mismatch: {name} {filename}")
        pred = pd.read_csv(val/name/"predictions.csv", keep_default_na=False)
        metrics = read(val/name/"metrics.json")
        if len(history) != 5 or best["epoch"] != metrics["epoch"]:
            raise ValueError(f"Epoch mismatch: {name}")
        if not pred[["text","group_id","label"]].equals(df[["text","group_id","label"]]):
            raise ValueError(f"Misaligned rows: {name}")
        df[name] = pred.predicted
        df[name+"_real"] = pred.p_real
        f1 = score(df.label, df[name])
        if not np.isclose(f1, metrics["macro_f1"], atol=1e-10, rtol=0):
            raise ValueError(f"Score mismatch {name}")
        err = df[name] != df.label
        rows.append(dict(model=name, epoch=best["epoch"], macro_f1=f1,
                         matched_length=score(df.label, df[name], weight),
                         equal_groups=score(df.label, df[name], 1/sizes),
                         errors=int(err.sum()), error_groups=df.loc[err,"group_id"].nunique(),
                         singleton_f1=score(df.label[sizes==1], df[name][sizes==1]),
                         fake_as_real=int((err & df.label.eq(0)).sum()),
                         real_as_fake=int((err & df.label.eq(1)).sum())))
    summary = pd.DataFrame(rows).set_index("model")
    summary.to_csv(dest/"sensitivity.csv")
    print(summary.to_string())
    a, b = df.M2.ne(df.label), df.M6.ne(df.label)
    df["case"] = np.select([a & b, a, b], ["both_wrong","M2_wrong","M6_wrong"], "both_correct")
    df["group_size"] = sizes
    df.loc[a | b].to_csv(dest/"paired_errors.csv", index_label="row_index", encoding="utf-8-sig")
    cases = df.groupby("case").agg(samples=("label","size"), groups=("group_id","nunique"))
    cases.to_csv(dest/"paired_counts.csv")
    print(cases)
    group = df.groupby(["group_id","label"]).agg(size=("case","size"),
                m2_wrong=("case",lambda s: s.isin(["M2_wrong","both_wrong"]).sum()),
                m6_wrong=("case",lambda s: s.isin(["M6_wrong","both_wrong"]).sum()))
    group.sort_values("m6_wrong", ascending=False).to_csv(dest/"groups.csv")
    print(group.nlargest(4,"m6_wrong"))
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    x, z = style(train), style(df)
    clf.fit(x, train.label)
    pred = clf.predict(z)
    predictors = []
    for col, coefficient in zip(x, clf[-1].coef_[0]):
        stump = DecisionTreeClassifier(max_depth=1, random_state=42).fit(x[[col]], train.label)
        predictions = stump.predict(z[[col]])
        predictors.append({"feature": col, "standardized_coefficient": coefficient,
                           "split": stump.tree_.threshold[0],
                           "single_feature_macro_f1": score(df.label, predictions),
                           "fake_mean": z.loc[df.label.eq(0), col].mean(),
                           "real_mean": z.loc[df.label.eq(1), col].mean()})
    pd.DataFrame(predictors).sort_values("single_feature_macro_f1", ascending=False).to_csv(
        dest/"style_features.csv", index=False)
    report = {"samples": len(df), "groups": df.group_id.nunique(), "singletons": int((sizes==1).sum()),
              "length_matched_weight": float(weight.sum()), "style_only_f1": score(df.label,pred),
              "style_only_matched_length": score(df.label,pred,weight),
              "paired_cluster_bootstrap_M2_minus_M6_pp_p025_p50_p975": bootstrap(df)}
    print(report)
    (dest/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    for i, col in enumerate(["fake_as_real","real_as_fake"]):
        bars = ax.barh(np.arange(len(summary))+(i-.5)*.34, summary[col], .32,
                       color=["#b04b31","#1c6783"][i], label=["Fake → Real","Real → Fake"][i])
        ax.bar_label(bars, padding=4)
    ax.set_yticks(range(len(summary)), MODELS)
    ax.invert_yaxis()
    ax.set(xlabel="Số mẫu dự đoán sai", title="Robust V2   /   Validation   ·   8.759 mẫu", xlim=(0,70))
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(dest/"errors.png", dpi=300)


if __name__ == "__main__":
    main()
