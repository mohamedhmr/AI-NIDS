import sys
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
from preprocess import prepare

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "network_traffic.csv"
    x, test, y, truth, weights, pipe, enc, names = prepare(path)
    model = XGBClassifier(n_estimators=120, max_depth=5, learning_rate=.1,
                          tree_method="hist", random_state=42, n_jobs=4)
    model.fit(x, y, sample_weight=weights)
    pred = model.predict(test)
    ids = list(range(len(enc.classes_)))
    print("Accuracy", accuracy_score(truth, pred))
    print(classification_report(truth, pred, labels=ids, target_names=enc.classes_,
                                digits=4, zero_division=0))
    print("Rows actual, columns predicted", enc.classes_)
    print(confusion_matrix(truth, pred, labels=ids))
    tmp = Path("nids_model.joblib.tmp")
    joblib.dump((model, pipe, enc, names), tmp, compress=3)
    tmp.replace("nids_model.joblib")
