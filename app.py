import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(
    page_title="FairFranchise – Swiss AI Navigator",
    page_icon="🇨🇭",
    layout="centered"
)
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True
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

CANTON_BASE_PREMIUM = {
    "CH_AVG": 412,
    "ZH": 455,
    "AG": 425,
    "BE": 465,
    "BS": 525,
    "GE": 550,
    "VD": 510,
    "LU": 410,
    "TI": 515,
}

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

CANTON_LABELS = {
    "EN": {
        "CH_AVG": "Swiss Average (Paper Benchmark)", "ZH": "Zurich (ZH)", "AG": "Aargau (AG)",
        "BE": "Bern (BE)", "BS": "Basel-Stadt (BS)", "GE": "Geneva (GE)",
        "VD": "Vaud (VD)", "LU": "Lucerne (LU)", "TI": "Ticino (TI)"
    },
    "DE": {
        "CH_AVG": "Schweizer Durchschnitt (Studien-Benchmark)", "ZH": "Zürich (ZH)", "AG": "Aargau (AG)",
        "BE": "Bern (BE)", "BS": "Basel-Stadt (BS)", "GE": "Genf (GE)",
        "VD": "Waadt (VD)", "LU": "Luzern (LU)", "TI": "Tessin (TI)"
    },
    "FR": {
        "CH_AVG": "Moyenne suisse (référence du rapport)", "ZH": "Zurich (ZH)", "AG": "Argovie (AG)",
        "BE": "Berne (BE)", "BS": "Bâle-Ville (BS)", "GE": "Genève (GE)",
        "VD": "Vaud (VD)", "LU": "Lucerne (LU)", "TI": "Tessin (TI)"
    },
    "IT": {
        "CH_AVG": "Media svizzera (riferimento del rapporto)", "ZH": "Zurigo (ZH)", "AG": "Argovia (AG)",
        "BE": "Berna (BE)", "BS": "Basilea Città (BS)", "GE": "Ginevra (GE)",
        "VD": "Vaud (VD)", "LU": "Lucerna (LU)", "TI": "Ticino (TI)"
    }
}

# --- 3. Multilingual UI Dictionary (EN / DE / FR / IT) ---
T = {
    "EN": {
        "title": "🇨🇭 FairFranchise",
        "subtitle": "Find the franchise that fits you",
        "privacy": "Educational AI prototype. No personal data is stored or logged (Swiss FADP privacy-first design).",
        "intro": "**Enter your own details below**, or load a benchmark profile from the paper:",
        "btn_lea": "Load Lea (27, healthy)",
        "btn_marco": "Load Marco (55, diabetic)",
        "btn_reset": "Reset / My Own Details",
        "name": "Your Name (optional, never stored)",
        "name_ph": "Enter your name...",
        "you": "you",
        "age": "Age",
        "height": "Height (cm)",
        "weight": "Weight (kg)",
        "bmi": "Calculated BMI:",
        "canton": "Canton",
        "current": "Current franchise (CHF)",
        "savings": "Available savings (CHF)",
        "smoker": "Smoker",
        "chronic": "Chronic condition",
        "last": "Last year's healthcare costs (CHF, from your insurer's statement)",
        "group": "Your cost group:",
        "model_pred": "Model prediction:",
        "used_calc": "Used for calculation:",
        "per_year": "/year",
        "warn": "**Protect Warning:** In a bad year, your current CHF {current:,} franchise could cost up to **CHF {max_loss:,}**—more than your savings of **CHF {savings:,}**.",
        "subsidy": "Check premium subsidies in {canton}",
        "rec": "**Recommended:** CHF {best:,} franchise (max. bad-year own cost: CHF {max_best:,})",
        "means_for": "What this means for {name}",
        "table_title": "Total Yearly Cost by Franchise Level",
        "col_f": "Franchise (CHF)",
        "col_tot": "Total Yearly Cost (CHF)",
        "col_max": "Max Bad-Year Own Cost (CHF)",
        "col_aff": "Affordable?",
        "yes_aff": "✅ Yes",
        "no_aff": "⚠️ Exceeds Savings",
        "disclaimer": "Orientation only, not medical or official insurance advice. No data is stored.",
        "exp_main": "With the **CHF {current:,}** franchise you save **CHF {disc:,.0f}** in premiums per year. With expected costs of **CHF {costs:,}** you would pay **CHF {tot_cur:,}** in total, compared with **CHF {tot_best:,}** with the **CHF {best:,}** franchise. In a bad year, the CHF {current:,} franchise can cost you up to **CHF {max_loss:,}**.",
        "exp_warn": " This exceeds your savings of **CHF {savings:,}**.",
        "exp_ok": " Your savings of **CHF {savings:,}** cover this worst-case risk.",
        "groups": {
            "ns_28": "Non-smoker, age ≤ 28", "ns_42": "Non-smoker, age 29–42",
            "ns_53": "Non-smoker, age 43–53", "ns_54": "Non-smoker, age 54+",
            "s_l30_44": "Smoker, BMI < 30, age ≤ 44", "s_l30_45": "Smoker, BMI < 30, age 45+",
            "s_g30_42": "Smoker, BMI ≥ 30, age ≤ 42", "s_g30_43": "Smoker, BMI ≥ 30, age 43+"
        }
    },
    "DE": {
        "title": "🇨🇭 FairFranchise",
        "subtitle": "Finden Sie die passende Franchise",
        "privacy": "KI-Prototyp zu Bildungszwecken. Es werden keine persönlichen Daten gespeichert (Datenschutz nach Schweizer DSG).",
        "intro": "**Geben Sie unten Ihre eigenen Angaben ein** oder laden Sie ein Beispielprofil aus dem Bericht:",
        "btn_lea": "Lea laden (27, gesund)",
        "btn_marco": "Marco laden (55, Diabetes)",
        "btn_reset": "Zurücksetzen / Eigene Daten",
        "name": "Ihr Name (optional, wird nicht gespeichert)",
        "name_ph": "Name eingeben...",
        "you": "Sie",
        "age": "Alter",
        "height": "Grösse (cm)",
        "weight": "Gewicht (kg)",
        "bmi": "Berechneter BMI:",
        "canton": "Kanton",
        "current": "Aktuelle Franchise (CHF)",
        "savings": "Verfügbare Ersparnisse (CHF)",
        "smoker": "Raucherin / Raucher",
        "chronic": "Chronische Erkrankung",
        "last": "Gesundheitskosten des letzten Jahres (CHF, gemäss Abrechnung)",
        "group": "Ihre Kostengruppe:",
        "model_pred": "Modellprognose:",
        "used_calc": "Verwendet für Berechnung:",
        "per_year": "/Jahr",
        "warn": "**Schutz-Warnung:** In einem schlechten Jahr kann Ihre aktuelle Franchise von CHF {current:,} bis zu **CHF {max_loss:,}** kosten – mehr als Ihre Ersparnisse von **CHF {savings:,}**.",
        "subsidy": "Prämienverbilligung prüfen ({canton})",
        "rec": "**Empfehlung:** Franchise CHF {best:,} (max. Eigenanteil in einem schlechten Jahr: CHF {max_best:,})",
        "means_for": "Was das für {name} bedeutet",
        "table_title": "Jährliche Gesamtkosten nach Franchisestufe",
        "col_f": "Franchise (CHF)",
        "col_tot": "Gesamtkosten pro Jahr (CHF)",
        "col_max": "Max. Eigenanteil (CHF)",
        "col_aff": "Tragbar?",
        "yes_aff": "✅ Ja",
        "no_aff": "⚠️ Übersteigt Ersparnisse",
        "disclaimer": "Nur zur Orientierung, keine medizinische oder offizielle Versicherungsberatung. Es werden keine Daten gespeichert.",
        "exp_main": "Mit der Franchise **CHF {current:,}** sparen Sie **CHF {disc:,.0f}** Prämien pro Jahr. Bei erwarteten Kosten von **CHF {costs:,}** zahlen Sie insgesamt **CHF {tot_cur:,}**, verglichen mit **CHF {tot_best:,}** bei der Franchise **CHF {best:,}**. In einem schlechten Jahr kann die Franchise CHF {current:,} bis zu **CHF {max_loss:,}** kosten.",
        "exp_warn": " Das übersteigt Ihre Ersparnisse von **CHF {savings:,}**.",
        "exp_ok": " Ihre Ersparnisse von **CHF {savings:,}** decken dieses Maximalrisiko ab.",
        "groups": {
            "ns_28": "Nichtraucher, Alter ≤ 28", "ns_42": "Nichtraucher, Alter 29–42",
            "ns_53": "Nichtraucher, Alter 43–53", "ns_54": "Nichtraucher, Alter 54+",
            "s_l30_44": "Raucher, BMI < 30, Alter ≤ 44", "s_l30_45": "Raucher, BMI < 30, Alter 45+",
            "s_g30_42": "Raucher, BMI ≥ 30, Alter ≤ 42", "s_g30_43": "Raucher, BMI ≥ 30, Alter 43+"
        }
    },
    "FR": {
        "title": "🇨🇭 FairFranchise",
        "subtitle": "Trouvez la franchise qui vous convient",
        "privacy": "Prototype d'IA éducatif. Aucune donnée personnelle n'est stockée (conforme à la LPD suisse).",
        "intro": "**Saisissez vos propres données ci-dessous** ou chargez un profil type du rapport :",
        "btn_lea": "Charger Lea (27, en bonne santé)",
        "btn_marco": "Charger Marco (55, diabétique)",
        "btn_reset": "Réinitialiser / Mes données",
        "name": "Votre prénom (facultatif, jamais enregistré)",
        "name_ph": "Entrez votre prénom...",
        "you": "vous",
        "age": "Âge",
        "height": "Taille (cm)",
        "weight": "Poids (kg)",
        "bmi": "IMC calculé :",
        "canton": "Canton",
        "current": "Franchise actuelle (CHF)",
        "savings": "Épargne disponible (CHF)",
        "smoker": "Fumeur / Fumeuse",
        "chronic": "Maladie chronique",
        "last": "Frais de santé de l'an dernier (CHF, selon décompte)",
        "group": "Votre groupe de coûts :",
        "model_pred": "Prédiction du modèle :",
        "used_calc": "Utilisé pour le calcul :",
        "per_year": "/an",
        "warn": "**Alerte de protection :** Lors d'une mauvaise année, votre franchise actuelle de CHF {current:,} peut vous coûter jusqu'à **CHF {max_loss:,}** — plus que votre épargne de **CHF {savings:,}**.",
        "subsidy": "Vérifier les subsides aux primes ({canton})",
        "rec": "**Recommandation :** Franchise CHF {best:,} (coût personnel max. : CHF {max_best:,})",
        "means_for": "Ce que cela signifie pour {name}",
        "table_title": "Coût annuel total par niveau de franchise",
        "col_f": "Franchise (CHF)",
        "col_tot": "Coût annuel total (CHF)",
        "col_max": "Part personnelle max. (CHF)",
        "col_aff": "Abordable ?",
        "yes_aff": "✅ Oui",
        "no_aff": "⚠️ Dépasse l'épargne",
        "disclaimer": "À titre indicatif uniquement, ne remplace pas un conseil médical ou officiel. Aucune donnée n'est conservée.",
        "exp_main": "Avec la franchise **CHF {current:,}**, vous économisez **CHF {disc:,.0f}** de primes par an. Avec des coûts prévus de **CHF {costs:,}**, vous paieriez **CHF {tot_cur:,}** au total, contre **CHF {tot_best:,}** avec la franchise **CHF {best:,}**. Lors d'une mauvaise année, la franchise CHF {current:,} peut coûter jusqu'à **CHF {max_loss:,}**.",
        "exp_warn": " Cela dépasse votre épargne de **CHF {savings:,}**.",
        "exp_ok": " Votre épargne de **CHF {savings:,}** couvre ce risque maximal.",
        "groups": {
            "ns_28": "Non-fumeur, âge ≤ 28", "ns_42": "Non-fumeur, âge 29–42",
            "ns_53": "Non-fumeur, âge 43–53", "ns_54": "Non-fumeur, âge 54+",
            "s_l30_44": "Fumeur, IMC < 30, âge ≤ 44", "s_l30_45": "Fumeur, IMC < 30, âge 45+",
            "s_g30_42": "Fumeur, IMC ≥ 30, âge ≤ 42", "s_g30_43": "Fumeur, IMC ≥ 30, âge 43+"
        }
    },
    "IT": {
        "title": "🇨🇭 FairFranchise",
        "subtitle": "Trova la franchigia adatta a te",
        "privacy": "Prototipo IA educativo. Nessun dato personale viene salvato (design conforme alla LPD svizzera).",
        "intro": "**Inserisci i tuoi dati qui sotto** oppure carica un profilo di riferimento dal rapporto:",
        "btn_lea": "Carica Lea (27, sana)",
        "btn_marco": "Carica Marco (55, diabetico)",
        "btn_reset": "Azzera / I miei dati",
        "name": "Il tuo nome (facoltativo, mai salvato)",
        "name_ph": "Inserisci il tuo nome...",
        "you": "te",
        "age": "Età",
        "height": "Altezza (cm)",
        "weight": "Peso (kg)",
        "bmi": "IMC calcolato:",
        "canton": "Cantone",
        "current": "Franchigia attuale (CHF)",
        "savings": "Risparmi disponibili (CHF)",
        "smoker": "Fumatore / Fumatrice",
        "chronic": "Malattia cronica",
        "last": "Costi sanitari dello scorso anno (CHF, dal conteggio)",
        "group": "Il tuo gruppo di costo:",
        "model_pred": "Previsione del modello:",
        "used_calc": "Usato per il calcolo:",
        "per_year": "/anno",
        "warn": "**Avviso di protezione:** In un anno sfortunato, la tua franchigia attuale di CHF {current:,} potrebbe costarti fino a **CHF {max_loss:,}** — più dei tuoi risparmi di **CHF {savings:,}**.",
        "subsidy": "Verifica i sussidi ai premi ({canton})",
        "rec": "**Consigliata:** Franchigia CHF {best:,} (costo personale max.: CHF {max_best:,})",
        "means_for": "Cosa significa per {name}",
        "table_title": "Costo annuo totale per livello di franchigia",
        "col_f": "Franchigia (CHF)",
        "col_tot": "Costo annuo totale (CHF)",
        "col_max": "Quota personale max. (CHF)",
        "col_aff": "Sostenibile?",
        "yes_aff": "✅ Sì",
        "no_aff": "⚠️ Supera i risparmi",
        "disclaimer": "Solo a scopo orientativo, non costituisce consulenza medica o assicurativa ufficiale. Nessun dato viene salvato.",
        "exp_main": "Con la franchigia **CHF {current:,}** risparmi **CHF {disc:,.0f}** di premi all'anno. Con costi previsti di **CHF {costs:,}** pagheresti **CHF {tot_cur:,}** in totale, rispetto a **CHF {tot_best:,}** con la franchigia **CHF {best:,}**. In un anno sfortunato, la franchigia CHF {current:,} può costare fino a **CHF {max_loss:,}**.",
        "exp_warn": " Questo supera i tuoi risparmi di **CHF {savings:,}**.",
        "exp_ok": " I tuoi risparmi di **CHF {savings:,}** coprono questo rischio massimo.",
        "groups": {
            "ns_28": "Non fumatore, età ≤ 28", "ns_42": "Non fumatore, età 29–42",
            "ns_53": "Non fumatore, età 43–53", "ns_54": "Non fumatore, età 54+",
            "s_l30_44": "Fumatore, IMC < 30, età ≤ 44", "s_l30_45": "Fumatore, IMC < 30, età 45+",
            "s_g30_42": "Fumatore, IMC ≥ 30, età ≤ 42", "s_g30_43": "Fumatore, IMC ≥ 30, età 43+"
        }
    }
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
    else:
        if bmi < 30:
            return "s_l30_44" if age <= 44 else "s_l30_45"
        else:
            return "s_g30_42" if age <= 42 else "s_g30_43"

def own_share(costs, f):
    return min(costs, f) + min(0.1 * max(costs - f, 0), 700)

def fair_franchise(age, bmi, smoker, savings, canton_code, current=2500, last_year_costs=0):
    base_annual_prem = CANTON_BASE_PREMIUM[canton_code] * 12
    predicted_usd = tree.predict(pd.DataFrame({"age": [age], "bmi": [bmi], "smoker": [int(smoker)]}))[0]
    predicted = predicted_usd * swiss_factor(age)
    costs = max(predicted, last_year_costs)

    totals = {f: round(base_annual_prem - DISCOUNT[f] + own_share(costs, f)) for f in DISCOUNT}
    warning = (current + 700) > savings
    affordable = [f for f in DISCOUNT if f + 700 <= savings] or [300]
    best = min(affordable, key=totals.get)
    return round(predicted), round(costs), totals, best, warning

# --- 4. Session State & Persona Presets ---
defaults = {
    "name": "Marco", "age": 55, "height": 175, "weight": 95, "smoker": False,
    "chronic": True, "last": 6000, "canton": "CH_AVG",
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
    "chronic": False, "last": 0, "canton": "CH_AVG", "current": 2500, "savings": 8000
}
MARCO_PROFILE = {
    "name": "Marco", "age": 55, "height": 175, "weight": 95, "smoker": False,
    "chronic": True, "last": 6000, "canton": "CH_AVG", "current": 2500, "savings": 2000
}
CUSTOM_PROFILE = {
    "name": "", "age": 30, "height": 170, "weight": 70, "smoker": False,
    "chronic": False, "last": 0, "canton": "ZH", "current": 2500, "savings": 3000
}

# --- 5. Language Toggle & User Interface ---
lang = st.radio(
    "Language / Sprache / Langue / Lingua",
    ["EN", "DE", "FR", "IT"],
    horizontal=True,
    label_visibility="collapsed"
)
txt = T[lang]

st.title(txt["title"])
st.markdown(f"#### {txt['subtitle']}")
st.caption(txt["privacy"])
st.markdown(txt["intro"])

col_p1, col_p2, col_p3 = st.columns(3)
with col_p1:
    st.button(txt["btn_lea"], width="stretch", on_click=set_persona, args=(LEA_PROFILE,))
with col_p2:
    st.button(txt["btn_marco"], width="stretch", on_click=set_persona, args=(MARCO_PROFILE,))
with col_p3:
    st.button(txt["btn_reset"], width="stretch", on_click=set_persona, args=(CUSTOM_PROFILE,))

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
    canton = st.selectbox(
        txt["canton"],
        list(CANTON_BASE_PREMIUM.keys()),
        format_func=lambda c: CANTON_LABELS[lang][c],
        key="canton"
    )
    current = st.selectbox(txt["current"], [300, 500, 1000, 1500, 2000, 2500], key="current")
    savings = st.number_input(txt["savings"], 0, 100000, step=100, key="savings")

smoker = st.checkbox(txt["smoker"], key="smoker")
chronic = st.checkbox(txt["chronic"], key="chronic")
last = st.number_input(txt["last"], 0, 100000, step=100, key="last") if chronic else 0

# --- 6. Results ---
predicted, costs, totals, best, warning = fair_franchise(age, bmi, smoker, savings, canton, current, last)
group_label = txt["groups"][cost_group_key(age, bmi, smoker)]
canton_display = CANTON_LABELS[lang][canton]

st.divider()
st.info(
    f"**{txt['group']}** {group_label} | "
    f"**{txt['model_pred']}** CHF {predicted:,}{txt['per_year']} | "
    f"**{txt['used_calc']}** CHF {costs:,}{txt['per_year']}"
)

if warning:
    warn_msg = txt["warn"].format(current=current, max_loss=current + 700, savings=savings)
    sub_msg = txt["subsidy"].format(canton=canton_display)
    st.error(f"{warn_msg}\n\n[{sub_msg}]({SUBSIDY_LINKS[canton]})")

st.success(txt["rec"].format(best=best, max_best=best + 700))

display_name = name.strip() if name.strip() else txt["you"]
st.subheader(txt["means_for"].format(name=display_name))

exp_text = txt["exp_main"].format(
    current=current, disc=DISCOUNT[current], costs=costs,
    tot_cur=totals[current], tot_best=totals[best], best=best, max_loss=current + 700
)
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
