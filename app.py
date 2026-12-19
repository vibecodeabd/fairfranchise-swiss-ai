import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(
    page_title="FairFranchise – Swiss AI Navigator",
    page_icon="🇨🇭",
    layout="centered"
)

# --- 1. Train & Cache the Exact Depth-3 Decision Tree ---
@st.cache_resource
def load_data_and_model():
    url = "https://raw.githubusercontent.com/krish1407/Medical-Cost-Personal-Datasets/master/insurance.csv"
    df = pd.read_csv(url)
    X = pd.DataFrame({
        "age": df["age"],
        "bmi": df["bmi"],
        "smoker": (df["smoker"] == "yes").astype(int)
    })
    y = df["charges"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    tree = DecisionTreeRegressor(
        criterion="absolute_error",
        max_depth=3,
        min_samples_leaf=20,
        random_state=42
    )
    tree.fit(X_train, y_train)
    return df, tree

df, tree = load_data_and_model()

# --- 2. Swiss FOPH Age-Group Calibration & Cantonal Data ---
SWISS_BY_AGE = {
    (18, 20): 2014, (21, 25): 2245, (26, 30): 2461, (31, 35): 2851,
    (36, 40): 2889, (41, 45): 3018, (46, 50): 3491, (51, 55): 4217,
    (56, 60): 4988, (61, 64): 6061
}

# Monthly base premium for CHF 300 franchise (CHF)
CANTON_BASE_PREMIUM = {
    "Swiss Average (Paper Benchmark)": 412,
    "Zurich (ZH)": 455,
    "Aargau (AG)": 425,
    "Bern (BE)": 465,
    "Basel-Stadt (BS)": 525,
    "Geneva (GE)": 550,
    "Vaud (VD)": 510,
    "Lucerne (LU)": 410,
    "Ticino (TI)": 515,
}

 SUBSIDY_LINKS = {
    "Swiss Average (Paper Benchmark)": "https://www.bag.admin.ch",
    "Zurich (ZH)": "https://www.svazurich.ch/ipv",
    "Aargau (AG)": "https://www.sva-ag.ch/ipv",
    "Bern (BE)": "https://www.asv.be.ch/ipv",
    "Basel-Stadt (BS)": "https://www.asb.bs.ch/ipv",
    "Geneva (GE)": "https://www.ge.ch/beneficier-subside-assurance-maladie",
    "Vaud (VD)": "https://www.vd.ch/sante-soins-et-handicap/assurance-maladie/subside-a-lassurance-maladie",
    "Lucerne (LU)": "https://www.was-luzern.ch/ausgleichskasse/praemienverbilligung",
    "Ticino (TI)": "https://www4.ti.ch/dss/ias/prestazioni-e-contributi/ripam",
}
