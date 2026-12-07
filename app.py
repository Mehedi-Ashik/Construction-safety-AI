import contextlib
import io
import os
import sys

import pandas as pd
import streamlit as st

# Newer pandas versions use Arrow-backed strings, which break scikit-learn indexing
try:
    pd.options.future.infer_string = False
except Exception:
    pass

# Make the script in src/ importable and keep generated plots next to the app
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import construction_safety as cs  # noqa: E402

st.set_page_config(page_title="Construction Equipment Safety Dispatch", layout="wide")
st.title("Construction Equipment Safety Dispatch")
st.caption("ADS 0613-214 AI Lab | Project 21 | Mehedi Hasan Ashik (251035037)")


@st.cache_data
def capture(stage):
    """Run one stage of the project script and return its printed log."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        getattr(cs, f"run_stage{stage}")()
    return buf.getvalue()


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1. Search", "2. CSP", "3. Supervised ML", "4. K-Means", "5. WEKA"]
)

with tab1:
    st.subheader("Stage 1: Route search on the site grid")
    st.write("BFS, DFS, DLS, IDDFS and A* on a 10x10 grid. Mud costs 3, blocked cells cannot be entered.")
    log = capture(1)
    st.code(log)
    st.image("stage1_search.png")

with tab2:
    st.subheader("Stage 2: Machine placement (CSP)")
    st.write("Six machines in 12 zones. Cranes avoid soft ground (Z5, Z6) and need a free neighbour zone.")
    log = capture(2)
    st.code(log)
    st.image("stage2_csp.png")

with tab3:
    st.subheader("Stage 3: KNN vs Decision Tree")
    log = capture(3)
    st.code(log)
    st.image("stage3_boundary.png")
    st.info("KNN is weaker here because engine hours (0-5000) dominate vibration (0-10) when features are not scaled.")

with tab4:
    st.subheader("Stage 4: K-Means with the Elbow method")
    log = capture(4)
    st.code(log)
    st.image("stage4_kmeans.png")

with tab5:
    st.subheader("Stage 5: WEKA (10-fold cross-validation, 200 instances)")
    st.table(pd.DataFrame(
        {
            "Classifier": ["J48", "Naive Bayes"],
            "Correct": ["171 / 200", "172 / 200"],
            "Accuracy": ["85.5%", "86.0%"],
            "Kappa": [0.6931, 0.7016],
            "ROC area": [0.849, 0.936],
        }
    ))
    st.write("SimpleKMeans (K=4, seed 10): within-cluster SSE = 46.05")
    c1, c2, c3 = st.columns(3)
    c1.image("results/weka_j48.png", caption="J48")
    c2.image("results/weka_nb.png", caption="Naive Bayes")
    c3.image("results/weka_kmeans.png", caption="SimpleKMeans")
