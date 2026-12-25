import re
import unicodedata

import pandas as pd


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_clean(paths):
    frames, rejected = [], {}
    for name, label in (("fake", 0), ("real", 1)):
        frame = pd.read_csv(paths[name], dtype=str, keep_default_na=False,
                            encoding="utf-8-sig", skip_blank_lines=False)
        if list(frame.columns) != ["text", "label"]:
            raise ValueError(f"Unexpected schema in {paths[name]}")
        frame["clean_text"] = frame.text.map(normalize)
        empty = frame.clean_text.eq("")
        error = frame.clean_text.str.fullmatch(
            r"#(?:NAME\?|VALUE!|REF!|N/A|DIV/0!|NUM!|NULL!)", flags=re.I)
        rejected[name] = {"empty": int(empty.sum()), "excel_error": int(error.sum())}
        frame = frame.loc[~(empty | error)].copy()
        if not frame.label.eq(str(label)).all():
            raise ValueError(f"Expected label {label} in {paths[name]}")
        frame["label"] = label
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), rejected
