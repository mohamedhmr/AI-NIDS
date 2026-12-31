import numpy as np
import pandas as pd

BASE = ["duration", "sent", "received", "bytes_sec"]

def normalize(df):
    d = df.copy()
    d.columns = d.columns.str.strip().str.lower()
    if d.columns.has_duplicates:
        raise ValueError("Duplicate column names")
    if "flow duration" in d:
        d = d.rename(columns={"flow duration":"duration", "total fwd packets":"sent",
            "total backward packets":"received", "flow bytes/s":"bytes_sec",
            "syn flag count":"syn", "rst flag count":"rst"})
        d["duration"] = pd.to_numeric(d.duration, errors="coerce") / 1e6
    elif "dur" in d:
        d = d.rename(columns={"dur":"duration", "spkts":"sent", "dpkts":"received"})
        if "attack_cat" in d:
            d["label"] = d.attack_cat.fillna("Normal")
        b = d[["sbytes","dbytes","duration"]].apply(pd.to_numeric, errors="coerce")
        d["bytes_sec"] = (b.sbytes + b.dbytes) / b.duration
    return d

def features(d, names):
    x = d[names].apply(pd.to_numeric, errors="coerce")
    x = x.where(np.isfinite(x) & (x >= 0))
    if x.empty or x.isna().all(axis=1).any():
        raise ValueError("Empty input or completely invalid flow")
    return x

def prepare(path):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_sample_weight

    d = normalize(pd.read_csv(path, encoding_errors="replace"))
    names = BASE + [c for c in ["syn", "rst"] if c in d]
    labels = d.label.astype("string").str.strip().replace(
        {"BENIGN":"Benign", "Normal":"Benign", "PortScan":"Port Scan", "0":"Benign"})
    valid = labels.notna() & labels.ne("")
    enc = LabelEncoder()
    y = enc.fit_transform(labels[valid].astype(str))
    if "Benign" not in enc.classes_ or len(enc.classes_) < 2 or np.bincount(y).min() < 2:
        raise ValueError("Require Benign and attack labels with at least two rows each")
    a, b, u, v = train_test_split(features(d[valid], names), y,
        test_size=.2, random_state=42, stratify=y)
    if a.isna().all().any() or len(np.unique(u)) != len(enc.classes_):
        raise ValueError("Insufficient training data")
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return (pipe.fit_transform(a), pipe.transform(b), u, v,
            compute_sample_weight("balanced", u), pipe, enc, names)
