import streamlit as st
import pandas as pd
from plotly import graph_objects as go
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os

st.set_page_config(page_title="Smart Prioritized Lead Extractor", layout="wide")

# Background gradient
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to right, #EEF2FF, #F9FAFB);
    }
    h1 { color: #2563EB; }
    .stButton>button {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        height: 3em;
        width: 12em;
        font-size: 16px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

TARGET_COUNTRIES = ["USA", "Canada", "UK", "France"]

# ---------------------------------------
# Hybrid scoring
# ---------------------------------------
def generate_dummy_training_data():
    X = []
    y = []
    rng = np.random.RandomState(42)
    for _ in range(200):
        title_len = rng.randint(5, 20)
        has_role = rng.randint(0, 2)
        has_key_title = rng.randint(0, 2)
        has_key_company = rng.randint(0, 2)
        is_target_country = rng.randint(0, 2)
        score = has_role*3 + has_key_title*2 + has_key_company + is_target_country
        y.append(1 if score >= 4 else 0)
        X.append([title_len, has_role, has_key_title, has_key_company, is_target_country])
    return np.array(X), np.array(y)

X_train, y_train = generate_dummy_training_data()
rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
rf_model.fit(X_train, y_train)

def score_leads(df, keyword, role):
    feature_list = []
    rule_scores = []
    for _, row in df.iterrows():
        title = str(row["Title"]).lower()
        company = str(row["Company"]).lower()

        title_len = len(title.split())
        has_role = 1 if role and role.lower() in title else 0
        has_key_title = 1 if keyword and keyword.lower() in title else 0
        has_key_company = 1 if keyword and keyword.lower() in company else 0
        is_target_country = 1 if row.get("Country") in TARGET_COUNTRIES else 0

        feature_list.append([title_len, has_role, has_key_title, has_key_company, is_target_country])

        base = 40  # lebih tinggi supaya hasil tidak terlalu rendah
        if has_role: base += 40
        if has_key_company: base += 20
        if is_target_country: base += 20
        rule_scores.append(base)

    if not feature_list:
        df["Score"] = []
        return df

    X_new = np.array(feature_list)
    prob = rf_model.predict_proba(X_new)[:, 1]

    hybrid_scores = []
    for ml_score, rule_score in zip(prob * 100, rule_scores):
        combined = (0.6 * ml_score + 0.4 * rule_score)
        hybrid_scores.append(int(combined))

    df["Score"] = hybrid_scores
    df = df.sort_values(by="Score", ascending=False)
    return df

# ---------------------------------------
# Styling
# ---------------------------------------
def color_score(val):
    if val >= 70:
        return 'background-color: #bbf7d0'
    elif val >= 50:
        return 'background-color: #fef08a'
    else:
        return 'background-color: #fecaca'

def show_score_pie(df):
    labels = ["High (>=70)", "Medium (50-69)", "Low (<50)"]
    values = [
        (df["Score"] >= 70).sum(),
        ((df["Score"] >= 50) & (df["Score"] < 70)).sum(),
        (df["Score"] < 50).sum()
    ]
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.3)])
    fig.update_layout(title="Score Distribution")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------
# Dummy scraper (read CSV instead of scraping)
# ---------------------------------------
@st.cache_data(show_spinner="Loading dummy leads...")
def live_scraper(keyword, role, limit=15):
    csv_file = "dummy_leads.csv"
    if not os.path.exists(csv_file):
        st.error(f"{csv_file} not found. Please place dummy_leads.csv in the same folder.")
        return pd.DataFrame()
    df = pd.read_csv(csv_file)
    return df.head(limit)

# ---------------------------------------
# UI
# ---------------------------------------
st.title("Smart Prioritized Lead Extractor (Dummy CSV Mode)")
st.markdown("Loads dummy leads from CSV, scores them using hybrid ML + rules, and visualizes results.")

col1, col2 = st.columns(2)
with col1:
    keyword = st.text_input("Keyword (e.g., fintech SaaS)", "fintech SaaS")
with col2:
    role = st.text_input("Role (e.g., Marketing Director)", "Marketing Director")

limit_results = st.slider("Number of results", 5, 30, 15)
min_score = st.slider("Minimum score to display", 0, 100, 50)

if st.button("Process Leads"):
    progress = st.progress(0)
    status_text = st.empty()

    # Step 1: Load dummy leads
    status_text.text("Step 1/3: Loading dummy leads...")
    df = live_scraper(keyword, role, limit=limit_results)
    time.sleep(0.5)
    progress.progress(33)

    if df.empty:
        status_text.text("No data found in dummy_leads.csv.")
        progress.empty()
    else:
        # Step 2: Scoring
        status_text.text("Step 2/3: Scoring leads (hybrid)...")
        df = score_leads(df, keyword, role)

        filtered = df[df["Score"] >= min_score]
        if filtered.empty:
            st.warning("No leads match the minimum score filter. Showing all results instead.")
            filtered = df
        df = filtered

        time.sleep(0.5)
        progress.progress(66)

        # Step 3: Render results
        status_text.text("Step 3/3: Rendering results...")
        time.sleep(0.5)
        progress.progress(100)

        progress.empty()
        status_text.empty()

        st.subheader("Lead Results")
        styled_df = df.style.applymap(color_score, subset=["Score"])
        st.write(styled_df)

        st.subheader("Score Summary")
        show_score_pie(df)

        st.divider()
        st.success("Data processed successfully. You can download the CSV below.")

        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV", csv, "leads.csv", "text/csv")
