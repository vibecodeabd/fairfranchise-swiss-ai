import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from translations import CANTON_LABELS, T

swiss_flag = '<svg width="36" height="36" viewBox="0 0 32 32" style="vertical-align: -5px; margin-right: 10px;"><rect width="32" height="32" rx="4" fill="#D52B1E"/><path d="M13 6h6v7h7v6h-7v7h-6v-7H6v-6h7z" fill="#FFF"/></svg>'
st.markdown(f"<h1 style='margin-bottom:0;'>{swiss_flag}FairFranchise</h1>", unsafe_allow_html=True)
# --- 1. Train & Cache the Depth-3 Decision Tree ---
@st.cache_resource
def load_data_and_model():
    url = "https://raw.githubusercontent.com/krish1407/Medical-Cost-Personal-Datasets/master/insurance.csv"
    df = pd.read_csv(url)
    X = pd.DataFrame({"age": df["age"], "bmi": df["bmi"], "smoker": (df["smoker"] == "yes").astype(int)})
    X_train, _, y_train, _ = train_test_split(X, df["charges"], test_size=0.2, random_state=42)
    tree = DecisionTreeRegressor(criterion="absolute_error", max_depth=3, min_samples_leaf=20, random_state=42)
    tree.fit(X_train, y_train)
    return df, tree

df, tree = load_data_and_model()

# --- 2. Swiss FOPH Age-Group Calibration & Cantonal Data ---
SWISS_BY_AGE = {
    (18, 20): 2014, (21, 25): 2245, (26, 30): 2461, (31, 35): 2851, (36, 40): 2889,
    (41, 45): 3018, (46, 50): 3491, (51, 55): 4217, (56, 60): 4988, (61, 64): 6061
}
CANTON_BASE_PREMIUM = {"CH_AVG": 412, "ZH": 455, "AG": 425, "BE": 465, "BS": 525, "GE": 550, "VD": 510, "LU": 410, "TI": 515}
SUBSIDY_LINKS = {
    "CH_AVG": "https://www.bag.admin.ch",
    "ZH": "https://www.svazurich.ch/ipv",
    "AG": "https://www.sva-ag.ch/ipv",
    "BE": "https://www.asv.be.ch/ipv",
    "BS": "https://www.asb.bs.ch/ipv",
    "GE": "https://www.ge.ch/beneficier-subside-assurance-maladie",
    "VD": "https://www.vd.ch/sante-soins-et-handicap/assurance-maladie/subside-a-lassurance-maladie",
    "LU": "https://www.was-luzern.ch/ausgleichskasse/praemienverbilligung",
    "TI": "https://www4.ti.ch/dss/ias/prestazioni-e-contributi/ripam",
}
DISCOUNT = {f: 0.7 * (f - 300) for f in [300, 500, 1000, 1500, 2000, 2500]}

def swiss_factor(age):
    for (lo, hi), chf in SWISS_BY_AGE.items():
        if lo <= age <= hi:
            return chf / df[(df["age"] >= lo) & (df["age"] <= hi)]["charges"].mean()
    return 0.25

def cost_group_key(age, bmi, smoker):
    if not smoker:
        if age <= 28: return "ns_28"
        if age <= 42: return "ns_42"
        if age <= 53: return "ns_53"
        return "ns_54"
    if bmi <= 29.97:
        return "s_l30_44" if age <= 44 else "s_l30_45"
    return "s_g30_42" if age <= 42 else "s_g30_43"

def own_share(costs, f):
    return min(costs, f) + min(0.1 * max(costs - f, 0), 700)

def fair_franchise(age, bmi, smoker, savings, canton_code, current=2500, last_year_costs=0):
    base_annual_prem = CANTON_BASE_PREMIUM[canton_code] * 12
    predicted = tree.predict(pd.DataFrame({"age": [age], "bmi": [bmi], "smoker": [int(smoker)]}))[0] * swiss_factor(age)
    costs = max(predicted, last_year_costs)
    totals = {f: round(base_annual_prem - DISCOUNT[f] + own_share(costs, f)) for f in DISCOUNT}
    warning = (current + 700) > savings
    affordable = [f for f in DISCOUNT if f + 700 <= savings]
    best = min(affordable, key=totals.get) if affordable else 300
    return round(predicted), round(costs), totals, best, warning

# --- 3. Session State & Persona Presets ---
LEA_PROFILE = {"name": "Lea", "age": 27, "height": 170, "weight": 64, "smoker": False, "chronic": False, "last": 0, "canton": "CH_AVG", "current": 2500, "savings": 8000}
MARCO_PROFILE = {"name": "Marco", "age": 55, "height": 175, "weight": 95, "smoker": False, "chronic": True, "last": 6000, "canton": "CH_AVG", "current": 2500, "savings": 2000}
CUSTOM_PROFILE = {"name": "", "age": 30, "height": 170, "weight": 70, "smoker": False, "chronic": False, "last": 0, "canton": "ZH", "current": 2500, "savings": 3000}

for k, v in MARCO_PROFILE.items():
    if k not in st.session_state:
        st.session_state[k] = v

def set_persona(p):
    for k, v in p.items():
        st.session_state[k] = v

# --- 4. Language Toggle & User Interface ---
lang = st.radio("Language", ["EN", "DE", "FR", "IT"], horizontal=True, label_visibility="collapsed")
txt = T[lang]



col_p1, col_p2, col_p3 = st.columns(3)
with col_p1: st.button(txt["btn_lea"], width="stretch", on_click=set_persona, args=(LEA_PROFILE,))
with col_p2: st.button(txt["btn_marco"], width="stretch", on_click=set_persona, args=(MARCO_PROFILE,))
with col_p3: st.button(txt["btn_reset"], width="stretch", on_click=set_persona, args=(CUSTOM_PROFILE,))

st.divider()
name = st.text_input(txt["name"], placeholder=txt["name_ph"], key="name")

c1, c2 = st.columns(2)
with c1:
    age = st.number_input(txt["age"], 18, 64, key="age")
    height = st.number_input(txt["height"], 140, 210, key="height")
    weight = st.number_input(txt["weight"], 40, 200, key="weight")
    bmi = weight / (height / 100) ** 2
    st.caption(f"{txt['bmi']} **{bmi:.1f}**")
with c2:
    canton = st.selectbox(txt["canton"], list(CANTON_BASE_PREMIUM.keys()), format_func=lambda c: CANTON_LABELS[lang][c], key="canton")
    current = st.selectbox(txt["current"], [300, 500, 1000, 1500, 2000, 2500], key="current")
    savings = st.number_input(txt["savings"], 0, 100000, step=100, key="savings")

smoker = st.checkbox(txt["smoker"], key="smoker")
chronic = st.checkbox(txt["chronic"], key="chronic")
last = st.number_input(txt["last"], 0, 100000, step=100, key="last") if chronic else 0

# --- 5. Results ---
predicted, costs, totals, best, warning = fair_franchise(age, bmi, smoker, savings, canton, current, last)
group_label = txt["groups"][cost_group_key(age, bmi, smoker)]

st.divider()
st.info(f"**{txt['group']}** {group_label} | **{txt['model_pred']}** CHF {predicted:,}{txt['per_year']} | **{txt['used_calc']}** CHF {costs:,}{txt['per_year']}")

if warning:
    warn_msg = txt["warn"].format(current=current, max_loss=current + 700, savings=savings)
    sub_msg = txt["subsidy"].format(canton=CANTON_LABELS[lang][canton])
    st.error(f"{warn_msg}\n\n[{sub_msg}]({SUBSIDY_LINKS[canton]})")

if best + 700 <= savings:
    st.success(txt["rec"].format(best=best, max_best=best + 700))
else:
    st.error(txt["none_covered"].format(best=best, max_best=best + 700, savings=savings))

display_name = name.strip() if name.strip() else txt["you"]
st.subheader(txt["means_for"].format(name=display_name))

exp_text = txt["exp_main"].format(current=current, disc=DISCOUNT[current], costs=costs, tot_cur=totals[current], tot_best=totals[best], best=best, max_loss=current + 700)
exp_text += txt["exp_warn"].format(savings=savings) if warning else txt["exp_ok"].format(savings=savings)
st.write(exp_text)

st.subheader(txt["table_title"])
table_df = pd.DataFrame({
    txt["col_f"]: list(totals.keys()),
    txt["col_tot"]: list(totals.values()),
    txt["col_max"]: [f + 700 for f in totals.keys()],
    txt["col_aff"]: [txt["yes_aff"] if (f + 700) <= savings else txt["no_aff"] for f in totals.keys()]
})
st.dataframe(table_df, width="stretch", hide_index=True)
st.caption(txt["disclaimer"])
