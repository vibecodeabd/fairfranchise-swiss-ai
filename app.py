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

DISCOUNT = {f: 0.7 * (f - 300) for f in [300, 500, 1000, 1500, 2000, 2500]}

def swiss_factor(age):
    for (lo, hi), chf in SWISS_BY_AGE.items():
        if lo <= age <= hi:
            return chf / df[(df["age"] >= lo) & (df["age"] <= hi)]["charges"].mean()
    return 0.25

def cost_group_label(age, bmi, smoker):
    if not smoker:
        if age <= 28: return "Non-smoker, age ≤ 28"
        if age <= 42: return "Non-smoker, age 29–42"
        if age <= 53: return "Non-smoker, age 43–53"
        return "Non-smoker, age 54+"
    else:
        if bmi < 30:
            return "Smoker, BMI < 30, age ≤ 44" if age <= 44 else "Smoker, BMI < 30, age 45+"
        else:
            return "Smoker, BMI ≥ 30, age ≤ 42" if age <= 42 else "Smoker, BMI ≥ 30, age 43+"

def own_share(costs, f):
    return min(costs, f) + min(0.1 * max(costs - f, 0), 700)

def fair_franchise(age, bmi, smoker, savings, canton, current=2500, last_year_costs=0):
    base_annual_prem = CANTON_BASE_PREMIUM[canton] * 12
    predicted_usd = tree.predict(pd.DataFrame({"age": [age], "bmi": [bmi], "smoker": [int(smoker)]}))[0]
    predicted = predicted_usd * swiss_factor(age)
    costs = max(predicted, last_year_costs)

    totals = {f: round(base_annual_prem - DISCOUNT[f] + own_share(costs, f)) for f in DISCOUNT}
    warning = (current + 700) > savings
    affordable = [f for f in DISCOUNT if f + 700 <= savings] or [300]
    best = min(affordable, key=totals.get)
    return round(predicted), round(costs), totals, best, warning

def explain(costs, totals, best, current, savings):
    text = (
        f"With the **CHF {current:,}** franchise you save **CHF {DISCOUNT[current]:,.0f}** in premiums per year. "
        f"With expected costs of **CHF {costs:,}** you would pay **CHF {totals[current]:,}** in total, "
        f"compared with **CHF {totals[best]:,}** with the **CHF {best:,}** franchise. "
        f"In a bad year, the CHF {current:,} franchise can cost you up to **CHF {current + 700:,}**."
    )
    if current + 700 > savings:
        text += f" This exceeds your savings of **CHF {savings:,}**."
    else:
        text += f" Your savings of **CHF {savings:,}** cover this worst-case risk."
    return text

# --- 3. Persona Presets (Matches Table 2 in Report) ---
defaults = {
    "name": "Marco",
    "age": 55, "height": 175, "weight": 95, "smoker": False,
    "chronic": True, "last": 6000, "canton": "Swiss Average (Paper Benchmark)",
    "current": 2500, "savings": 2000
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def set_persona(p):
    for k, v in p.items():
        st.session_state[k] = v

LEA_PROFILE = {
    "name": "Lea", "age": 27, "height": 170, "weight": 64, "smoker": False,
    "chronic": False, "last": 0, "canton": "Swiss Average (Paper Benchmark)",
    "current": 2500, "savings": 8000
}

MARCO_PROFILE = {
    "name": "Marco", "age": 55, "height": 175, "weight": 95, "smoker": False,
    "chronic": True, "last": 6000, "canton": "Swiss Average (Paper Benchmark)",
    "current": 2500, "savings": 2000
}

CUSTOM_PROFILE = {
    "name": "", "age": 30, "height": 170, "weight": 70, "smoker": False,
    "chronic": False, "last": 0, "canton": "Zurich (ZH)",
    "current": 2500, "savings": 3000
}

# --- 4. User Interface ---
st.title("🇨🇭 FairFranchise – Find the franchise that fits you")
st.caption("Educational AI prototype. No personal data is stored or logged (Swiss FADP privacy-first design).")

st.markdown("**Enter your own details below**, or load a benchmark profile from the paper:")

col_p1, col_p2, col_p3 = st.columns(3)
with col_p1:
    st.button("Load Lea (27, healthy)", width="stretch", on_click=set_persona, args=(LEA_PROFILE,))
with col_p2:
    st.button("Load Marco (55, diabetic)", width="stretch", on_click=set_persona, args=(MARCO_PROFILE,))
with col_p3:
    st.button("Reset / My Own Details", width="stretch", on_click=set_persona, args=(CUSTOM_PROFILE,))

st.divider()

name = st.text_input("Your Name (optional, never stored)", placeholder="Enter your name...", key="name")

c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 64, key="age")
    height = st.number_input("Height (cm)", 140, 210, key="height")
    weight = st.number_input("Weight (kg)", 40, 200, key="weight")
    bmi = weight / (height / 100) ** 2
    st.caption(f"Calculated BMI: **{bmi:.1f}**")
with c2:
    canton = st.selectbox("Canton", list(CANTON_BASE_PREMIUM.keys()), key="canton")
    current = st.selectbox("Current franchise (CHF)", [300, 500, 1000, 1500, 2000, 2500], key="current")
    savings = st.number_input("Available savings (CHF)", 0, 100000, step=100, key="savings")

smoker = st.checkbox("Smoker", key="smoker")
chronic = st.checkbox("Chronic condition", key="chronic")
last = st.number_input(
    "Last year's healthcare costs (CHF, from your insurer's statement)",
    0, 100000, step=100, key="last"
) if chronic else 0

# --- 5. Results ---
predicted, costs, totals, best, warning = fair_franchise(age, bmi, smoker, savings, canton, current, last)

st.divider()
st.info(
    f"**Your cost group:** {cost_group_label(age, bmi, smoker)} | "
    f"**Model prediction:** CHF {predicted:,}/year | **Used for calculation:** CHF {costs:,}/year"
)

if warning:
    st.error(
        f"**Protect Warning:** In a bad year, your current CHF {current:,} franchise could cost up to "
        f"**CHF {current + 700:,}**—more than your savings of **CHF {savings:,}**.\n\n"
        f"[Check premium subsidies in {canton}]({SUBSIDY_LINKS[canton]})"
    )

st.success(f"**Recommended:** CHF {best:,} franchise (max. bad-year own cost: CHF {best + 700:,})")

display_name = name.strip() if name.strip() else "you"
st.subheader(f"What this means for {display_name}")
st.write(explain(costs, totals, best, current, savings))

st.subheader("Total Yearly Cost by Franchise Level")
table_df = pd.DataFrame({
    "Franchise (CHF)": list(totals.keys()),
    "Total Yearly Cost (CHF)": list(totals.values()),
    "Max Bad-Year Own Cost (CHF)": [f + 700 for f in totals.keys()],
    "Affordable?": ["✅ Yes" if (f + 700) <= savings else "⚠️ Exceeds Savings" for f in totals.keys()]
})
st.dataframe(table_df, width="stretch", hide_index=True)

st.caption("Orientation only, not medical or official insurance advice. No data is stored.")
