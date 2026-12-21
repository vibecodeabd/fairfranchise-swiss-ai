# FairFranchise – Swiss Health Insurance Franchise Navigator

**FairFranchise** is an interactive educational AI prototype developed for the ZHAW School of Management and Law course *Leading Digital Transformation and AI* (`w.BA.XX.WPM-LDT.XX.2026-HS`, Prompt Competition). It helps adults in Switzerland (ages 18–64) compare all six statutory basic-insurance franchise levels (CHF 300 to CHF 2,500) by combining an explainable cost estimate, plain-language trade-offs, and a savings-based affordability check.

**Live app:** https://fairfranchise-swiss-ai.streamlit.app/

## What the app does
- **Predict:** Trains an explainable depth-3 decision tree (`DecisionTreeRegressor`, `criterion="absolute_error"`, `max_depth=3`, `min_samples_leaf=20`, `random_state=42`) on age, BMI, and smoking status to assign users to one of eight cost groups, then scales the US median prediction to Swiss levels using age-specific Federal Office of Public Health (FOPH) averages. Users with a chronic condition can also enter their previous year's healthcare costs (`max(predicted, last_year_costs)`).
- **Explain:** Displays total annual cost (`annual premium - legal maximum 70% discount + cost sharing up to franchise + CHF 700`) for all six franchise levels and generates a plain-language summary from fixed templates.
- **Protect:** Flags when the user's current franchise exceeds their available savings (`franchise + CHF 700 > savings`), links to the relevant cantonal premium-subsidy office, and—when savings are below CHF 1,000 so no level is covered—displays CHF 300 as the **lowest-risk level** with a warning and a referral to free budget counselling.
- **Four languages:** Full interface and warnings in English (**EN**), German (**DE**), French (**FR**), and Italian (**IT**), plus built-in presets for the paper's personas (**Lea** and **Marco**).

## Files
- `app.py` — Main Streamlit application (data loading, depth-3 decision tree training/caching, Swiss age-group scaling, legal cost calculation, Protect logic, and UI).
- `translations.py` — Multilingual UI strings, cost-group labels, warnings, and canton names in EN, DE, FR, and IT.
- `fairfranchise_model.joblib` — Serialised model artifact stored in the repository (note: `app.py` currently trains and caches the depth-3 tree directly on startup via `@st.cache_resource` rather than loading this `.joblib` file).
- `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`).

## How to run locally
```bash
git clone https://github.com/vibecodeabd/fairfranchise-swiss-ai.git
cd fairfranchise-swiss-ai
pip install -r requirements.txt
streamlit run app.py
```

## Data source
`app.py` loads the 1,338-row Medical Cost Personal Dataset (originally published by M. Choi, 2018, on Kaggle: `https://www.kaggle.com/datasets/mirichoi0218/insurance`) from the public GitHub CSV mirror:
- `https://raw.githubusercontent.com/krish1407/Medical-Cost-Personal-Datasets/master/insurance.csv`

Age-specific Swiss scaling uses 2024 FOPH average gross costs per insured person by age group (hard-coded in `SWISS_BY_AGE` in `app.py`).

## Known limitations
- **US training data:** The predictive model is trained on US medical charges; the age-specific Swiss scaling factor adjusts the cost level as a modelling assumption, not the underlying Swiss cost structure or variance.
- **Illustrative premiums for 8 cantons only:** `CANTON_BASE_PREMIUM` contains illustrative monthly premiums for 8 cantons (`ZH`, `AG`, `BE`, `BS`, `GE`, `VD`, `LU`, `TI`) plus the Swiss average benchmark (`CH_AVG`, CHF 412/month), applying the maximum legal 70% franchise discount (Art. 95 para. 2bis KVV).
- **No managed-care models or accident cover:** Does not model HMO, Telmed, family-doctor discounts, accident-cover exclusion, or the CHF 15/day hospital contribution.
- **Simplified liquidity check:** Compares available savings only against maximum regular cost sharing (`franchise + CHF 700`), without accounting for monthly income, fixed expenses, or debts.
- **Privacy notice:** A short one-line disclaimer ("No data is stored") is displayed at the bottom of the app; a dedicated privacy notice text exists in `translations.py` (`"privacy"`) but is not yet rendered in `app.py` (planned).

## Disclaimer
Orientation only—this educational prototype does not constitute medical, legal, or official health insurance advice. No personal data entered in the app is stored or logged.
