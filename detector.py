import joblib
import numpy as np
import pandas as pd
from xgboost import DMatrix
from preprocess import normalize, features

class Detector:
    def __init__(self, path="nids_model.joblib"):
        self.model, self.pipe, self.enc, self.names = joblib.load(path)

    def predict(self, flows):
        x = self.pipe.transform(features(normalize(flows), self.names))
        p = self.model.predict_proba(x)
        k = p.argmax(axis=1)
        c = self.model.get_booster().predict(DMatrix(x), pred_contribs=True,
                                             strict_shape=True)[:, :, :-1]
        if c.shape[1] == 1:
            scores = c[:, 0] * (2*k[:, None]-1)
        else:
            scores = c[np.arange(len(k)), k]
        def explain(row):
            return ", ".join(f"{self.names[i]} {row[i]:+.2f}"
                             for i in np.argsort(-abs(row))[:3])
        return pd.DataFrame(dict(prediction=self.enc.inverse_transform(k),
            confidence=p.max(axis=1), contributions=[explain(r) for r in scores]),
            index=flows.index)

    def detect(self, flow):
        return self.predict(pd.DataFrame([flow])).iloc[0].to_dict()
