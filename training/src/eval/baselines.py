from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier


def fit_baseline(variant, train, seed):
    """Fit only on train. M0 uses whitespace length, M1 uses segmented tokens."""
    if variant == "M0":
        model = DecisionTreeClassifier(max_depth=1, random_state=seed)
    elif variant == "M1":
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000,
                            sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"),
            LogisticRegression(max_iter=500, random_state=seed))
    else:
        raise ValueError(variant)
    return model.fit(inputs(variant, train), train.label)


def inputs(variant, frame):
    if variant == "M0":
        return frame.clean_text.str.split().str.len().to_numpy()[:, None]
    return frame.segmented_text
