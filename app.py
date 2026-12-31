from pathlib import Path
import pandas as pd
import streamlit as st
from detector import Detector
from generate_data import generate

st.set_page_config(page_title="Flow monitor", layout="wide")
st.title("Network intrusion monitor")
path = Path("nids_model.joblib")
if not path.exists():
    st.error("Run python train.py first.")
    st.stop()

@st.cache_resource
def load(version):
    return Detector()

engine = load(path.stat().st_mtime_ns)
s = st.session_state
mode = st.radio("Source", ["Simulation", "CSV"], horizontal=True)
if st.button("Reset results") or s.get("source") != (mode, id(engine)):
    s.source = (mode, id(engine))
    s.total, s.counts, s.log, s.results = 0, {}, pd.DataFrame(), None

def record(df):
    out = engine.predict(df).reset_index(drop=True)
    out.insert(0, "flow", range(s.total+1, s.total+len(out)+1))
    out["processed_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    alerts = out[out.prediction != "Benign"]
    for name, count in alerts.prediction.value_counts().items():
        s.counts[name] = s.counts.get(name, 0) + int(count)
    s.total += len(out)
    s.log = pd.concat([alerts.iloc[::-1], s.log], ignore_index=True).head(200)
    return out, len(alerts)

live = False
if mode == "Simulation":
    live = st.toggle("Run simulated traffic")
else:
    file = st.file_uploader("Flow CSV, maximum 50,000 rows", type="csv")
    if file and st.button("Analyze CSV"):
        s.total, s.counts, s.log, s.results = 0, {}, pd.DataFrame(), None
        try:
            file.seek(0)
            data = pd.read_csv(file, nrows=50001)
            if len(data) > 50000:
                raise ValueError("Split the file into batches of 50,000 rows or fewer")
            s.results, _ = record(data)
        except (ValueError, KeyError) as e:
            st.error(str(e))
    if s.results is not None:
        st.download_button("Download predictions", s.results.to_csv(index=False),
                           "predictions.csv", "text/csv")

@st.fragment(run_every=1 if live else None)
def monitor():
    if live:
        _, n = record(generate(10).drop(columns="label"))
        if n:
            st.warning(f"{n} suspected intrusions in the latest 10 flows")
    a, b = st.columns(2)
    a.metric("Total flows", s.total)
    b.metric("Threats detected", sum(s.counts.values()))
    st.subheader("Threat breakdown")
    if s.counts:
        st.bar_chart(pd.Series(s.counts, name="Flows"))
    st.subheader("Alert log · latest 200")
    st.dataframe(s.log, hide_index=True)
    st.caption("Confidence is a model probability. Contributions are signed margin changes.")

monitor()
