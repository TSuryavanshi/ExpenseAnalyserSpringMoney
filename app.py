import os, re, json, pickle, warnings
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = Path("finscope_model.pkl")
LABEL_PATH = Path("finscope_labels.pkl")
CORRECTIONS_PATH = Path("finscope_corrections.csv")

CATEGORIES = [
    "Food & Drinks", "Travel", "Shopping", "Bills & Utilities",
    "Loans (EMI)", "Healthcare", "Entertainment", "Investments",
    "Education", "Groceries", "Income", "ATM Withdrawal",
    "Insurance", "Transfers", "Others",
]

PALETTE = {
    "bg":"#FAFAFA",
    "card":"#FFFFFF",
    "border":"#D9DBD9",
    "accent":"#30AB84",
    "green":"#30AB84",
    "red":"#CC6666",
    "yellow":"#F59E0B",
    "purple":"#8B7FD1",
    "text":"#1A1A1A",
    "subtext":"#83837F",
}

CAT_COLORS = [
    "#30AB84","#2385C5","#F59E0B","#CC6666","#8B7FD1",
    "#3BC99A","#268A6A","#5DADE2","#D4A24C","#B98BC9",
    "#7FC8A9","#4C9F70","#E8A87C","#A3D9C9","#9AA5B1",
]

RULES: list[tuple[str, list[str]]] = [
    ("Food & Drinks", [
        r"\bswiggy\b", r"\bzomato\b", r"\brestaurant\b", r"\bcafe\b",
        r"\bbakery\b", r"\bdhaba\b", r"\bfood\b", r"\bpav\b",
        r"\bwada pav\b", r"\bshree maharaja\b", r"\bmaharaja\b",
        r"\bfruits\b", r"\bnivruti\b", r"\bkunvar bahadur\b",
        r"\bganesh co\b", r"\bshree ganesh\b", r"\bgarden wada\b",
        r"\bchaha\b",r"\bchai\b",r"\btea\b",r"\bcoffee\b"
    ]),
    ("Travel", [
        r"\birctc\b", r"\btrain\b", r"\bflight\b", r"\bairport\b",
        r"\buber\b", r"\bola\b", r"\brapido\b", r"\bbus\b", r"\bcab\b",
        r"\bhotel\b", r"\bairbnb\b", r"\btaxi\b", r"\bmakemytrip\b",
        r"\byatra\b", r"\bgoibibo\b",
    ]),
    ("Groceries", [
        r"\bbigbasket\b", r"\bgrofer\b", r"\bzepto\b", r"\bblinkit\b",
        r"\bjiomart\b", r"\bdmart\b", r"\bsuper market\b", r"\bsupermarket\b",
        r"\bvegetable\b", r"\bkirana\b", r"\bdorabjee\b",
        r"\bratandeep super\b", r"\bkirana\b",
    ]),
    ("Loans (EMI)", [
        r"\bemi\b", r"\bloan\b", r"\brepayment\b", r"\bhome loan\b",
        r"\bcar loan\b", r"\bpersonal loan\b", r"\bbajaj.*hfl\b",
        r"\bhdbfs\b", r"\basba\b",
    ]),
    ("Bills & Utilities", [
        r"\belectricity\b", r"\bwater bill\b", r"\bgas\b", r"\bwifi\b",
        r"\bbroadband\b", r"\bjio\b", r"\bairtel\b", r"\bvodafone\b",
        r"\bbsnl\b", r"\btelecom\b", r"\binternet\b", r"\binstaalertchg\b",
        r"\bsms chg\b", r"\bdebit card.*fee\b", r"\bannual fee\b",
        r"\bmygate\b", r"\bmaintenance\b", r"\brecharge\b", r"\bnet\b", r"\binternet\b",
    ]),
    ("Healthcare", [
        r"\bhospital\b", r"\bpharmacy\b", r"\bclinic\b", r"\bdoctor\b",
        r"\bmedical\b", r"\bmedicine\b", r"\bdrug\b", r"\blab\b",
        r"\bdiagnostic\b", r"\bapollo\b", r"\bfortis\b", r"\bmax health\b",
    ]),
    ("Education", [
        r"\bschool\b", r"\bcollege\b", r"\buniversity\b", r"\bfees\b",
        r"\btuition\b", r"\bcourse\b", r"\bcoaching\b", r"\beducation\b",
        r"\bkids ac\b", r"\bnew kids\b",
    ]),
    ("Entertainment", [
        r"\bbookmyshow\b", r"\bnetflix\b", r"\bprime\b", r"\bhotstar\b",
        r"\bspotify\b", r"\bzee5\b", r"\bcinema\b", r"\btheatre\b",
        r"\bgame\b", r"\bsteam\b", r"\bplaystation\b",
    ]),
    ("ATM Withdrawal", [
        r"\batm\b", r"\bcash withdrawal\b", r"\bwithdrawal\b",
    ]),
    ("Insurance", [
        r"\binsurance\b", r"\blic\b", r"\bpremium\b", r"\bpolicy\b",
        r"\bterm plan\b", r"\bhealth cover\b",
    ]),
    ("Shopping", [
        r"\bamazon\b", r"\bflipcart\b", r"\bflipart\b", r"\bmeesho\b",
        r"\bmntra\b", r"\bzara\b", r"\bh&m\b", r"\bshopify\b",
        r"\bfresh signature\b", r"\bhafele\b", r"\bpoona hardware\b",
        r"\btrent hypermark\b", r"\bwani enterprise\b", r"\bchimney\b",
        r"\bfan\b",
    ]),
     ("Transfers", [
        r"\bimps\b", r"\bneft\b", r"\brtgs\b", r"\bupi\b",
        r"\bsweep transfer to\b", r"\bibt\b", r"\btransfer\b",
        r"\bib:sent money\b", r"\bib:savings\b", r"\bib:jan\b",
        r"\bib:feb\b", r"\bib:mar\b", r"\bib:apr\b", r"\bib:may\b",
        r"\bib:jun\b", r"\bib:jul\b", r"\bib:aug\b", r"\bib:sep\b",
        r"\bib:oct\b", r"\bib:nov\b", r"\bib:dec\b",
        r"\bib:maintenance\b", r"\bib:april\b",
    ]),
    ("Investments", [
        r"\bmf utilities\b", r"\bach.*bd.*mf\b", r"\bach d.*mf\b",
        r"\bsip\b", r"\bmutual fund\b", r"\bkotak neo neotr\b",
        r"\b3in1\b", r"\blump\b", r"\binvestment\b", r"\bdemat\b",
        r"\bkotak securities\b", r"\bnse\b", r"\binvest\b", r'\blump\b'
    ]),
    ("Income", [
        r"\bsalary\b", r"\bpayroll\b", r"\bstipend\b", r"\bbonus\b",
        r"\bfreelance\b", r"\bincome\b", r"\binterest paid\b", r"\bint\.pd\b",
        r"\bnach.*cr\b", r"\bpraj fNL\b", r"\bkoil fin div\b",
        r"\breliance industries\b", r"\birb infra\b", r"\birbinfrastructure\b",
        r"\bkoel int div\b", r"\bdividend\b", r"\bfd premat proceeds\b",
        r"\bsweep trf from\b", r"\binterest_credit\b",
        r"\bkotak securities\b", r"\bift-kotak\b",
    ]),
]

def rule_classify(narration: str) -> str | None:
    """Return category string or None if no rule matches."""
    text = str(narration).lower()
    for category, patterns in RULES:
        for pat in patterns:
            if re.search(pat, text):
                return category
    return None

@st.cache_resource(show_spinner=False)
def load_or_init_model():
    if MODEL_PATH.exists() and LABEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            pipeline = pickle.load(f)
        with open(LABEL_PATH, "rb") as f:
            le = pickle.load(f)
        return pipeline, le
    return None, None

def save_model(pipeline, le):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    with open(LABEL_PATH, "wb") as f:
        pickle.dump(le, f)

def train_model(df_labeled: pd.DataFrame):
    """Train RF on labeled rows (rules + user corrections) and persist."""
    X = df_labeled["narration"].astype(str).str.lower()
    y = df_labeled["category"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
        )),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X, y_enc)
    save_model(pipeline, le)
    st.cache_resource.clear()
    return pipeline, le

def load_corrections() -> pd.DataFrame:
    """Load persisted user corrections; returns empty df if none yet."""
    if CORRECTIONS_PATH.exists():
        try:
            return pd.read_csv(CORRECTIONS_PATH)
        except Exception:
            pass
    return pd.DataFrame(columns=["narration", "category", "source"])

def save_corrections(df: pd.DataFrame):
    """Append / upsert new corrections into the persistent store."""
    existing = load_corrections()
    combined = pd.concat([existing, df], ignore_index=True)
    combined = (combined
                .drop_duplicates(subset=["narration"], keep="last")
                .reset_index(drop=True))
    combined.to_csv(CORRECTIONS_PATH, index=False)
    return combined

def retrain_with_corrections(df_current: pd.DataFrame,
                             edited_df: pd.DataFrame) -> tuple[int, int]:
    orig = df_current[["narration", "category"]].copy().rename(columns={"category": "orig_cat"})
    edited = edited_df[["narration", "category"]].copy()
    merged = edited.merge(orig, on="narration", how="left")
    changed = merged[merged["category"] != merged["orig_cat"]].copy()
    changed["source"] = "user"

    if changed.empty:
        return 0, len(load_corrections())

    all_corrections = save_corrections(changed[["narration", "category", "source"]])

    auto_labeled = df_current[df_current["category"].notna()][["narration", "category"]].copy()
    corr_narrations = set(all_corrections["narration"].str.lower())
    auto_labeled = auto_labeled[
        ~auto_labeled["narration"].str.lower().isin(corr_narrations)
    ]
    train_set = pd.concat([
        auto_labeled,
        all_corrections[["narration", "category"]],
    ], ignore_index=True).drop_duplicates(subset=["narration"], keep="last")

    if len(train_set) >= 10:
        train_model(train_set)

    return len(changed), len(all_corrections)

def classify_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'category' and 'label_source' columns using rules then ML fallback."""
    df = df.copy()

    # ── Load user corrections to apply them first ─────────────────────────
    corrections = load_corrections()
    corr_map: dict[str, str] = {}
    if not corrections.empty:
        corr_map = dict(zip(
            corrections["narration"].str.lower(),
            corrections["category"]
        ))

    # ── Initialise columns ────────────────────────────────────────────────
    df["category"] = None
    df["label_source"] = None

    # 1. Manual corrections take highest priority
    if corr_map:
        manual_mask = df["narration"].str.lower().isin(corr_map)
        df.loc[manual_mask, "category"] = df.loc[manual_mask, "narration"].str.lower().map(corr_map)
        df.loc[manual_mask, "label_source"] = "manual"

    # 2. Rule-based classification for anything not yet labelled
    needs_label = df["label_source"].isna()
    rule_results = df.loc[needs_label, "narration"].apply(rule_classify)
    rule_hit = needs_label & rule_results.notna()
    df.loc[rule_hit, "category"] = rule_results[rule_hit]
    df.loc[rule_hit, "label_source"] = "rules"

    # 3. ML fallback for remaining unlabelled rows
    unlabeled_mask = df["label_source"].isna()
    n_unlabeled = unlabeled_mask.sum()

    pipeline, le = load_or_init_model()

    if pipeline is not None and n_unlabeled > 0:
        preds = pipeline.predict(
            df.loc[unlabeled_mask, "narration"].astype(str).str.lower()
        )
        df.loc[unlabeled_mask, "category"] = le.inverse_transform(preds)
        df.loc[unlabeled_mask, "label_source"] = "ml"
    elif n_unlabeled > 0:
        df.loc[unlabeled_mask, "category"] = "Others"
        df.loc[unlabeled_mask, "label_source"] = "ml"

    # 4. Auto-train / update model on rule-labeled rows
    labeled = df[df["label_source"] == "rules"]
    if len(labeled) >= 30:
        train_model(labeled[["narration", "category"]])

    return df

def find_section_row(df_raw: pd.DataFrame, keyword: str) -> int | None:
    for idx, row in df_raw.iterrows():
        if str(row.iloc[0]).strip().lower() == keyword.lower():
            return idx
    return None

def parse_deposit_sheet(df_raw: pd.DataFrame) -> dict:
    row_summary  = find_section_row(df_raw, "summary")
    row_holders  = find_section_row(df_raw, "holders")
    row_txn      = find_section_row(df_raw, "transactions")

    summary_df = pd.DataFrame()
    if row_summary is not None and row_holders is not None:
        header_row = row_summary + 1
        data_start = row_summary + 2
        data_end   = row_holders
        cols = df_raw.iloc[header_row].tolist()
        raw  = df_raw.iloc[data_start:data_end].reset_index(drop=True)
        raw.columns = cols
        summary_df = raw.dropna(how="all")

    holders_df = pd.DataFrame()
    if row_holders is not None and row_txn is not None:
        header_row = row_holders + 1
        data_start = row_holders + 2
        data_end   = row_txn
        cols = df_raw.iloc[header_row].tolist()
        raw  = df_raw.iloc[data_start:data_end].reset_index(drop=True)
        raw.columns = cols
        holders_df = raw.dropna(how="all")

    txn_df = pd.DataFrame()
    if row_txn is not None:
        header_row = row_txn + 1
        data_start = row_txn + 2
        cols = df_raw.iloc[header_row].tolist()
        raw  = df_raw.iloc[data_start:].reset_index(drop=True)
        raw.columns = cols
        txn_df = raw.dropna(how="all")

    return {"summary": summary_df, "holders": holders_df, "transactions": txn_df}


def load_file(uploaded_file) -> dict:
    xl = pd.ExcelFile(uploaded_file)
    deposit_sheets = [s for s in xl.sheet_names if "deposit" in s.lower()]

    all_summary, all_holders, all_txn = [], [], []

    for sheet in deposit_sheets:
        df_raw = xl.parse(sheet, header=None)
        parsed = parse_deposit_sheet(df_raw)
        if not parsed["summary"].empty:
            all_summary.append(parsed["summary"])
        if not parsed["holders"].empty:
            all_holders.append(parsed["holders"])
        if not parsed["transactions"].empty:
            all_txn.append(parsed["transactions"])

    summary_df = pd.concat(all_summary, ignore_index=True) if all_summary else pd.DataFrame()
    holders_df = pd.concat(all_holders, ignore_index=True) if all_holders else pd.DataFrame()
    txn_df     = pd.concat(all_txn,     ignore_index=True) if all_txn     else pd.DataFrame()

    if not txn_df.empty:
        txn_df.columns = [str(c).strip() for c in txn_df.columns]
        txn_df = txn_df.rename(columns={
            "transactionTimestamp": "timestamp",
            "type": "type",
            "narration": "narration",
            "amount": "amount",
            "currentBalance": "currentBalance",
            "linkedAccRef": "linkedAccRef",
        })
        txn_df["timestamp"] = pd.to_datetime(txn_df["timestamp"], errors="coerce")
        txn_df["amount"]    = pd.to_numeric(txn_df["amount"], errors="coerce").abs()
        txn_df["currentBalance"] = pd.to_numeric(txn_df["currentBalance"], errors="coerce")
        txn_df = txn_df.dropna(subset=["timestamp", "amount"])
        txn_df = txn_df.sort_values("timestamp").reset_index(drop=True)
        txn_df["month"] = txn_df["timestamp"].dt.to_period("M")
        txn_df["month_label"] = txn_df["timestamp"].dt.strftime("%b %Y")
        txn_df = classify_transactions(txn_df)

    return {"summary": summary_df, "holders": holders_df, "transactions": txn_df}


# ═══════════════════════════════════════════════════════════════════════════
#  HELPER — numbers & formatting
# ═══════════════════════════════════════════════════════════════════════════

def fmt_inr(val: float) -> str:
    if val >= 1e7:
        return f"₹{val/1e7:.2f} Cr"
    if val >= 1e5:
        return f"₹{val/1e5:.2f} L"
    return f"₹{val:,.0f}"


def compute_stats(df: pd.DataFrame) -> dict:
    credits = df[df["type"].str.upper() == "CREDIT"]["amount"].sum()
    debits  = df[df["type"].str.upper() == "DEBIT"]["amount"].sum()
    savings = credits - debits
    rate    = round((savings / credits * 100), 2) if credits else 0.0
    invest  = df[df["category"] == "Investments"]["amount"].sum()
    return {
        "income": credits,
        "expenses": debits,
        "savings": savings,
        "savings_rate": rate,
        "investments": invest,
        "transactions": len(df),
    }


def fmt_duration(df: pd.DataFrame) -> str:
    """
    Return a human-readable duration string from first to last transaction.
    Format: 'Jan 2024 → Mar 2025  (15 months)'
    Months are always in chronological order.
    """
    if df.empty or "timestamp" not in df.columns:
        return ""
    valid = df["timestamp"].dropna().sort_values()
    if valid.empty:
        return ""
    first = valid.iloc[0]
    last  = valid.iloc[-1]
    # Number of calendar months between first and last (inclusive)
    n_months = (last.year - first.year) * 12 + (last.month - first.month) + 1
    first_str = first.strftime("%b %Y")
    last_str  = last.strftime("%b %Y")
    if first_str == last_str:
        return first_str
    return f"{first_str} → {last_str}  ({n_months} month{'s' if n_months != 1 else ''})"


# ═══════════════════════════════════════════════════════════════════════════
#  CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════════

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=PALETTE["text"], family="Poppins, sans-serif"),
    margin=dict(t=40, b=40, l=10, r=10),
)


def chart_balance_trend(df: pd.DataFrame, title="Balance Trend") -> go.Figure:
    """Line chart of currentBalance over time with enriched hover (type + narration)."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)

    # Build per-point hover labels
    type_col = df_sorted["type"].str.upper() if "type" in df_sorted.columns else pd.Series([""] * len(df_sorted))
    narr_col = df_sorted["narration"] if "narration" in df_sorted.columns else pd.Series([""] * len(df_sorted))

    type_emoji = type_col.map(lambda t: "🟢 CREDIT" if t == "CREDIT" else ("🔴 DEBIT" if t == "DEBIT" else t))

    custom_data = list(zip(type_emoji, narr_col))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_sorted["timestamp"],
        y=df_sorted["currentBalance"],
        mode="lines",
        line=dict(color=PALETTE["accent"], width=2),
        fill="tozeroy",
        fillcolor="rgba(48,171,132,0.10)",
        name="Balance",
        customdata=custom_data,
        hovertemplate=(
            "<b>%{x|%d %b %Y}</b><br>"
            "Balance: ₹%{y:,.2f}<br>"
            "%{customdata[0]}<br>"
            "<span style='color:#83837F'>%{customdata[1]}</span>"
            "<extra></extra>"
        ),
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=title, font=dict(size=14, color=PALETTE["subtext"])),
        xaxis=dict(showgrid=False, zeroline=False, color=PALETTE["subtext"]),
        yaxis=dict(showgrid=True, gridcolor=PALETTE["border"], zeroline=False, color=PALETTE["subtext"]),
        showlegend=False,
    )
    return fig


def chart_category_donut(df: pd.DataFrame, title="Spend by Category") -> go.Figure:
    cat_data = (
        df[df["type"].str.upper() == "DEBIT"]
        .groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig = go.Figure(go.Pie(
        labels=cat_data["category"],
        values=cat_data["amount"],
        hole=0.55,
        marker=dict(colors=CAT_COLORS, line=dict(color=PALETTE["bg"], width=2)),
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>₹%{value:,.2f} (%{percent})<extra></extra>",
        textfont=dict(size=11),
        # Force 2 decimal places on percent labels
        texttemplate="%{label}<br>%{percent:.2%}",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=title, font=dict(size=14, color=PALETTE["subtext"])),
        showlegend=False,
    )
    return fig


def chart_monthly_income_expense(df: pd.DataFrame) -> go.Figure:
    monthly = (
        df.groupby(["month_label", "type"])["amount"]
        .sum()
        .reset_index()
    )
    month_order = df.sort_values("timestamp")["month_label"].unique().tolist()
    monthly["month_label"] = pd.Categorical(monthly["month_label"], categories=month_order, ordered=True)
    monthly = monthly.sort_values("month_label")

    credits = monthly[monthly["type"].str.upper() == "CREDIT"]
    debits  = monthly[monthly["type"].str.upper() == "DEBIT"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=credits["month_label"], y=credits["amount"],
        name="Income", marker_color=PALETTE["green"],
        hovertemplate="<b>%{x}</b><br>Income: ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=debits["month_label"], y=debits["amount"],
        name="Expenses", marker_color=PALETTE["red"],
        hovertemplate="<b>%{x}</b><br>Expenses: ₹%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Monthly Income vs Expenses", font=dict(size=14, color=PALETTE["subtext"])),
        barmode="group",
        xaxis=dict(showgrid=False, color=PALETTE["subtext"]),
        yaxis=dict(showgrid=True, gridcolor=PALETTE["border"], color=PALETTE["subtext"]),
        legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        bargap=0.25,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
#  UI COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════

def metric_card(label: str, value: str, delta: str = "", color: str = "#30AB84") -> str:
    delta_html = f'<div style="color:{PALETTE["subtext"]};font-size:11px;margin-top:2px">{delta}</div>' if delta else ""
    return f"""
    <div style="
        background:{PALETTE['card']};
        border:1px solid {PALETTE['border']};
        border-radius:16px;
        padding:18px 20px;
        text-align:center;
        box-shadow:0px 4px 16px 0px rgba(0,0,0,0.06);
    ">
        <div style="color:{PALETTE['subtext']};font-size:12px;font-weight:500;letter-spacing:0.5px;text-transform:uppercase">{label}</div>
        <div style="color:{color};font-size:24px;font-weight:700;margin-top:6px">{value}</div>
        {delta_html}
    </div>"""


def stat_pill(label: str, value: str, color: str = "#30AB84") -> str:
    return f"""
    <div style="
        background:{PALETTE['card']};
        border:1px solid {PALETTE['border']};
        border-radius:12px;
        padding:14px 18px;
        flex:1;min-width:140px;
        box-shadow:0px 4px 16px 0px rgba(0,0,0,0.06);
    ">
        <div style="color:{PALETTE['subtext']};font-size:11px;text-transform:uppercase;letter-spacing:0.5px">{label}</div>
        <div style="color:{color};font-size:20px;font-weight:700;margin-top:4px">{value}</div>
    </div>"""


def duration_banner(df: pd.DataFrame) -> str:
    """Render a compact duration chip above quick stats."""
    dur = fmt_duration(df)
    if not dur:
        return ""
    return (
        f'<div style="display:inline-flex;align-items:center;gap:8px;'
        f'background:{PALETTE["card"]};border:1px solid {PALETTE["border"]};'
        f'border-radius:20px;padding:6px 14px;margin-bottom:14px">'
        f'<span style="font-size:13px">🗓️</span>'
        f'<span style="color:{PALETTE["subtext"]};font-size:12px;text-transform:uppercase;'
        f'letter-spacing:0.5px;font-weight:500">Period</span>'
        f'<span style="color:{PALETTE["accent"]};font-size:13px;font-weight:600">{dur}</span>'
        f'</div>'
    )


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW (all accounts)
# ═══════════════════════════════════════════════════════════════════════════

def page_overview(data: dict, accounts: list[dict]):
    txn_all = data["transactions"]

    # ── 1. Current Balance cards ────────────────────────────────────────────
    st.markdown("### 💳 Current Balance")
    cols = st.columns(1 + len(accounts))
    total_bal = sum(a["balance"] for a in accounts)
    with cols[0]:
        st.markdown(
            metric_card("Total Balance", fmt_inr(total_bal), color=PALETTE["accent"]),
            unsafe_allow_html=True,
        )
    for i, acc in enumerate(accounts):
        with cols[i + 1]:
            label = f"A/C {acc['masked']}"
            badge = "(Joint)" if acc["type"] == "JOINT" else ""
            st.markdown(
                metric_card(label + badge, fmt_inr(acc["balance"]), acc["bank"]),
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 2. Quick Stats ──────────────────────────────────────────────────────
    st.markdown("### 📊 Quick Stats")

    all_months = sorted(txn_all["month_label"].unique().tolist(),
                        key=lambda m: datetime.strptime(m, "%b %Y"))
    view_mode = st.radio("View", ["Total", "Monthly"], horizontal=True, key="ov_view")

    if view_mode == "Monthly":
        sel_month = st.selectbox("Select Month", all_months, index=len(all_months) - 1, key="ov_month")
        df_view = txn_all[txn_all["month_label"] == sel_month]
    else:
        df_view = txn_all

    # Duration banner (always shows the full dataset range)
    st.markdown(duration_banner(df_view), unsafe_allow_html=True)

    s = compute_stats(df_view)

    pill_html = '<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:4px">'
    pill_html += stat_pill("Income",        fmt_inr(s["income"]),      PALETTE["green"])
    pill_html += stat_pill("Expenses",      fmt_inr(s["expenses"]),    PALETTE["red"])
    pill_html += stat_pill("Savings",       fmt_inr(s["savings"]),
                           PALETTE["green"] if s["savings"] >= 0 else PALETTE["red"])
    pill_html += stat_pill("Savings Rate",  f"{s['savings_rate']:.2f}%", PALETTE["yellow"])
    pill_html += stat_pill("Investments",   fmt_inr(s["investments"]), PALETTE["purple"])
    pill_html += stat_pill("Transactions",  str(s["transactions"]),    PALETTE["accent"])
    pill_html += "</div>"
    st.markdown(pill_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 3. Visuals ──────────────────────────────────────────────────────────
    st.markdown("### 📈 Visuals")
    vis_mode = st.radio("View", ["Total", "Monthly"], horizontal=True, key="ov_vis")

    if vis_mode == "Monthly":
        sel_month_v = st.selectbox("Select Month", all_months,
                                   index=len(all_months) - 1, key="ov_vis_month")
        df_vis = txn_all[txn_all["month_label"] == sel_month_v]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_balance_trend(df_vis, f"Balance Trend – {sel_month_v}"),
                            use_container_width=True)
        with c2:
            st.plotly_chart(chart_category_donut(df_vis, f"Spend – {sel_month_v}"),
                            use_container_width=True)
    else:
        df_vis = txn_all
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_balance_trend(df_vis), use_container_width=True)
        with c2:
            st.plotly_chart(chart_category_donut(df_vis), use_container_width=True)
        st.plotly_chart(chart_monthly_income_expense(df_vis), use_container_width=True)

    # ── 4. Editable Transactions ────────────────────────────────────────────
    editable_transaction_table(txn_all, scope_key="overview", data=data)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: SINGLE ACCOUNT ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════

def page_account(data: dict, acc: dict):
    txn_all = data["transactions"]
    df_acc  = txn_all[txn_all["linkedAccRef"] == acc["ref"]].copy()

    st.markdown(f"### 💳 {acc['bank']} — `{acc['masked']}` ({'Joint' if acc['type']=='JOINT' else 'Single'})")

    st.markdown(
        metric_card("Current Balance", fmt_inr(acc["balance"]), color=PALETTE["accent"]),
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 📊 Quick Stats")
    all_months = sorted(df_acc["month_label"].unique().tolist(),
                        key=lambda m: datetime.strptime(m, "%b %Y"))

    view_mode = st.radio("View", ["Total", "Monthly"], horizontal=True, key=f"acc_{acc['ref']}_view")
    if view_mode == "Monthly":
        sel_month = st.selectbox("Month", all_months, index=len(all_months) - 1,
                                 key=f"acc_{acc['ref']}_month")
        df_view = df_acc[df_acc["month_label"] == sel_month]
    else:
        df_view = df_acc

    # Duration banner
    st.markdown(duration_banner(df_view), unsafe_allow_html=True)

    s = compute_stats(df_view)
    pill_html = '<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:4px">'
    pill_html += stat_pill("Income",       fmt_inr(s["income"]),     PALETTE["green"])
    pill_html += stat_pill("Expenses",     fmt_inr(s["expenses"]),   PALETTE["red"])
    pill_html += stat_pill("Savings",      fmt_inr(s["savings"]),
                           PALETTE["green"] if s["savings"] >= 0 else PALETTE["red"])
    pill_html += stat_pill("Savings Rate", f"{s['savings_rate']:.2f}%", PALETTE["yellow"])
    pill_html += stat_pill("Investments",  fmt_inr(s["investments"]), PALETTE["purple"])
    pill_html += stat_pill("Transactions", str(s["transactions"]),   PALETTE["accent"])
    pill_html += "</div>"
    st.markdown(pill_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 📈 Visuals")
    vis_mode = st.radio("View", ["Total", "Monthly"], horizontal=True,
                        key=f"acc_{acc['ref']}_vis")

    if vis_mode == "Monthly":
        sel_month_v = st.selectbox("Month", all_months, index=len(all_months) - 1,
                                   key=f"acc_{acc['ref']}_vis_month")
        df_vis = df_acc[df_acc["month_label"] == sel_month_v]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_balance_trend(df_vis, f"Balance – {sel_month_v}"),
                            use_container_width=True)
        with c2:
            st.plotly_chart(chart_category_donut(df_vis, f"Spend – {sel_month_v}"),
                            use_container_width=True)
    else:
        df_vis = df_acc
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_balance_trend(df_vis), use_container_width=True)
        with c2:
            st.plotly_chart(chart_category_donut(df_vis), use_container_width=True)
        st.plotly_chart(chart_monthly_income_expense(df_vis), use_container_width=True)

    editable_transaction_table(df_acc, scope_key=f"acc_{acc['ref']}", data=data)


# ═══════════════════════════════════════════════════════════════════════════
#  EDITABLE TRANSACTION TABLE + RETRAIN
# ═══════════════════════════════════════════════════════════════════════════

# Badge HTML for label_source values
_SOURCE_BADGE = {
    "rules":  ("#F59E0B", "📏 Rules"),
    "ml":     ("#8B7FD1", "🤖 ML"),
    "manual": ("#30AB84", "✏️ Manual"),
}

def _source_badge_html(source: str) -> str:
    color, label = _SOURCE_BADGE.get(str(source).lower(), ("#83837F", source))
    return (
        f'<span style="background:rgba(0,0,0,0.03);border:1px solid {color}33;'
        f'color:{color};border-radius:6px;padding:2px 7px;font-size:11px;'
        f'font-weight:600;white-space:nowrap">{label}</span>'
    )


def editable_transaction_table(df: pd.DataFrame, scope_key: str, data: dict):
    DISPLAY_COLS = ["timestamp", "type", "narration", "amount",
                    "currentBalance", "category", "label_source"]
    if "linkedAccRef" in df.columns and scope_key == "overview":
        DISPLAY_COLS = ["timestamp", "type", "narration", "amount",
                        "currentBalance", "category", "label_source", "linkedAccRef"]

    avail = [c for c in DISPLAY_COLS if c in df.columns]
    df_show = (df[avail]
               .sort_values("timestamp", ascending=False)
               .reset_index(drop=True))

    prev_corrections = load_corrections()
    total_corr = len(prev_corrections)

    with st.expander("🗃️ Transactions", expanded=False):

        # ── Info banner ─────────────────────────────────────────────────────
        banner_color = PALETTE["green"] if total_corr > 0 else PALETTE["subtext"]

        # Source legend
        legend_html = " &nbsp;".join(
            f'<span style="color:{c};font-size:11px;font-weight:600">{l}</span>'
            for c, l in _SOURCE_BADGE.values()
        )

        st.markdown(
            f'<div style="background:{PALETTE["card"]};border:1px solid {PALETTE["border"]};'
            f'border-radius:10px;padding:12px 16px;margin-bottom:12px;'
            f'display:flex;align-items:center;justify-content:space-between;gap:16px">'
            f'<div style="font-size:13px;color:{PALETTE["text"]}">'
            f'✏️ <b>Edit categories</b> directly in the table below. '
            f'Click <b>Save &amp; Retrain</b> to teach the model your corrections.</div>'
            f'<div style="display:flex;flex-direction:column;align-items:flex-end;gap:4px">'
            f'<div style="white-space:nowrap;font-size:12px;color:{banner_color};font-weight:600">'
            f'🧠 {total_corr} correction{"s" if total_corr != 1 else ""} stored</div>'
            f'<div style="display:flex;gap:8px;align-items:center">{legend_html}</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # ── Filters ─────────────────────────────────────────────────────────
        fc1, fc2, fc3, fc4 = st.columns([2, 2, 2, 3])
        with fc1:
            type_filter = st.selectbox(
                "Type", ["All", "CREDIT", "DEBIT"],
                key=f"{scope_key}_type_filter"
            )
        with fc2:
            cat_filter = st.selectbox(
                "Category", ["All"] + CATEGORIES,
                key=f"{scope_key}_cat_filter"
            )
        with fc3:
            src_filter = st.selectbox(
                "Label Source", ["All", "rules", "ml", "manual"],
                key=f"{scope_key}_src_filter"
            )
        with fc4:
            search_term = st.text_input(
                "Search narration", placeholder="e.g. swiggy, emi, upi…",
                key=f"{scope_key}_search"
            )

        df_filtered = df_show.copy()
        if type_filter != "All":
            df_filtered = df_filtered[df_filtered["type"].str.upper() == type_filter]
        if cat_filter != "All":
            df_filtered = df_filtered[df_filtered["category"] == cat_filter]
        if src_filter != "All":
            df_filtered = df_filtered[df_filtered["label_source"] == src_filter]
        if search_term:
            df_filtered = df_filtered[
                df_filtered["narration"].str.contains(search_term, case=False, na=False)
            ]

        st.caption(f"Showing {len(df_filtered):,} of {len(df_show):,} transactions")

        # ── Editable grid ────────────────────────────────────────────────────
        column_config = {
            "timestamp":      st.column_config.DatetimeColumn("Date",           width="medium", disabled=True),
            "type":           st.column_config.TextColumn("Type",               width="small",  disabled=True),
            "narration":      st.column_config.TextColumn("Narration",          width="large",  disabled=True),
            "amount":         st.column_config.NumberColumn("Amount (₹)",       width="small",  disabled=True, format="₹%.2f"),
            "currentBalance": st.column_config.NumberColumn("Balance (₹)",      width="small",  disabled=True, format="₹%.2f"),
            "category":       st.column_config.SelectboxColumn(
                                  "Category ✏️",
                                  width="medium",
                                  options=CATEGORIES,
                                  required=True,
                              ),
            "label_source":   st.column_config.TextColumn(
                                  "Label Source",
                                  width="small",
                                  disabled=True,
                                  help="📏 Rules = matched by keyword rule | 🤖 ML = predicted by model | ✏️ Manual = corrected by you",
                              ),
            "linkedAccRef":   st.column_config.TextColumn("Account",            width="medium", disabled=True),
        }

        edited_df = st.data_editor(
            df_filtered,
            column_config=column_config,
            use_container_width=True,
            height=420,
            hide_index=True,
            key=f"{scope_key}_editor",
        )

        # ── Detect changes live ──────────────────────────────────────────────
        changed_mask = edited_df["category"].values != df_filtered["category"].values
        n_pending = int(changed_mask.sum())

        col_a, col_b, col_c = st.columns([2, 2, 3])

        with col_a:
            if n_pending:
                st.markdown(
                    f'<div style="background:rgba(48,171,132,0.10);border:1px solid {PALETTE["accent"]};'
                    f'border-radius:8px;padding:8px 14px;font-size:13px;color:{PALETTE["accent"]}">'
                    f'⚡ {n_pending} unsaved change{"s" if n_pending != 1 else ""}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="color:{PALETTE["subtext"]};font-size:13px;padding:8px 0">'
                    f'No pending changes</div>',
                    unsafe_allow_html=True,
                )

        with col_b:
            save_clicked = st.button(
                "💾 Save & Retrain",
                type="primary",
                disabled=(n_pending == 0),
                key=f"{scope_key}_save_btn",
            )

        with col_c:
            if total_corr > 0:
                if st.button("🗑️ Clear All Corrections", key=f"{scope_key}_clear_btn"):
                    if CORRECTIONS_PATH.exists():
                        CORRECTIONS_PATH.unlink()
                    st.cache_resource.clear()
                    st.success("All corrections cleared. Model reset to rules-only baseline.")
                    st.rerun()

        # ── Save & retrain ───────────────────────────────────────────────────
        if save_clicked and n_pending > 0:
            with st.spinner("Saving corrections and retraining model…"):
                full_current = data["transactions"].copy()
                n_new, n_total = retrain_with_corrections(full_current, edited_df)

            st.success(
                f"✅ {n_new} correction{'s' if n_new != 1 else ''} saved — "
                f"{n_total} total corrections in memory. Model retrained!"
            )

            changed_rows = edited_df[changed_mask][["narration", "category"]].copy()
            orig_cats = df_filtered[changed_mask]["category"].values
            changed_rows.insert(1, "was", orig_cats)
            changed_rows.columns = ["Narration", "Was", "Now"]

            st.markdown(
                f'<div style="font-size:12px;font-weight:600;color:{PALETTE["subtext"]};'
                f'margin:12px 0 6px">Changes applied:</div>',
                unsafe_allow_html=True,
            )
            rows_html = ""
            for _, r in changed_rows.iterrows():
                rows_html += (
                    f'<tr>'
                    f'<td style="padding:6px 10px;color:{PALETTE["text"]};max-width:340px;'
                    f'overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{r["Narration"]}</td>'
                    f'<td style="padding:6px 10px;color:{PALETTE["red"]};white-space:nowrap">{r["Was"]}</td>'
                    f'<td style="padding:6px 4px;color:{PALETTE["subtext"]}">→</td>'
                    f'<td style="padding:6px 10px;color:{PALETTE["green"]};white-space:nowrap">{r["Now"]}</td>'
                    f'</tr>'
                )
            st.markdown(
                f'<div style="background:{PALETTE["card"]};border:1px solid {PALETTE["border"]};'
                f'border-radius:10px;overflow:auto;max-height:220px">'
                f'<table style="width:100%;border-collapse:collapse;font-size:12px">'
                f'<thead><tr>'
                f'<th style="padding:8px 10px;color:{PALETTE["subtext"]};text-align:left;'
                f'border-bottom:1px solid {PALETTE["border"]}">Narration</th>'
                f'<th style="padding:8px 10px;color:{PALETTE["subtext"]};text-align:left;'
                f'border-bottom:1px solid {PALETTE["border"]}">Was</th>'
                f'<th style="border-bottom:1px solid {PALETTE["border"]}"></th>'
                f'<th style="padding:8px 10px;color:{PALETTE["subtext"]};text-align:left;'
                f'border-bottom:1px solid {PALETTE["border"]}">Now</th>'
                f'</tr></thead>'
                f'<tbody>{rows_html}</tbody>'
                f'</table></div>',
                unsafe_allow_html=True,
            )
            st.rerun()

        # ── Corrections history ──────────────────────────────────────────────
        if total_corr > 0:
            with st.expander(f"📚 Correction History ({total_corr} records)", expanded=False):
                st.dataframe(
                    prev_corrections[["narration", "category"]]
                    .rename(columns={"narration": "Narration", "category": "Corrected Category"}),
                    use_container_width=True,
                    height=250,
                )


# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

/* Scope everything to Streamlit's own stable containers instead of the
   fragile, auto-generated [class*="css"] wildcard — that wildcard was
   matching internal flex/grid wrapper divs and breaking their layout
   (that's what was making the charts render skewed). */

[data-testid="stAppViewContainer"] {{
    background: {PALETTE['bg']};
    color: {PALETTE['text']};
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
}}

/* The top toolbar/header strip — left dark by default, now matched to bg */
[data-testid="stHeader"] {{
    background: {PALETTE['bg']} !important;
}}
[data-testid="stToolbar"] {{
    background: transparent !important;
}}

[data-testid="stMain"] {{ background: {PALETTE['bg']}; }}

section[data-testid="stSidebar"] {{
    background: {PALETTE['card']} !important;
    border-right: 1px solid {PALETTE['border']};
}}
section[data-testid="stSidebar"] * {{ color: {PALETTE['text']} !important; }}

/* Force readable text color on generic content, without touching layout
   wrappers — targets text-bearing elements only */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li,
[data-testid="stMarkdownContainer"] {{
    color: {PALETTE['text']};
}}

h1, h2, h3, h4, h5, h6 {{ color: {PALETTE['text']} !important; }}

div[data-testid="stMetric"] {{
    background: {PALETTE['card']};
    border: 1px solid {PALETTE['border']};
    border-radius:16px;
    padding:16px;
    box-shadow:0px 4px 16px 0px rgba(0,0,0,0.06);
}}
div[data-testid="stMetric"] * {{ color: {PALETTE['text']}; }}

/* Radio & checkbox: browser-native dot/box color, set explicitly so it
   doesn't fall back to OS dark default */
input[type="radio"], input[type="checkbox"] {{
    accent-color: {PALETTE['accent']};
}}
div[role="radiogroup"] label {{ color: {PALETTE['subtext']} !important; }}
div[role="radiogroup"] label[data-checked="true"] {{ color: {PALETTE['accent']} !important; }}

.stButton > button, button[kind="primary"] {{
    background: {PALETTE['accent']} !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    box-shadow:0px 4px 16px 0px rgba(0,0,0,0.12);
}}
.stButton > button * {{ color: #FFFFFF !important; }}

/* Inputs, selects, text areas */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-baseweb="select"] {{
    background: {PALETTE['card']} !important;
    color: {PALETTE['text']} !important;
    border-color: {PALETTE['border']} !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
    background: {PALETTE['card']};
    border: 1px solid {PALETTE['border']};
    border-radius: 12px;
}}
[data-testid="stExpander"] summary {{ color: {PALETTE['text']} !important; }}

/* Tabs */
button[data-baseweb="tab"] {{ color: {PALETTE['subtext']} !important; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {PALETTE['accent']} !important; }}
[data-baseweb="tab-highlight"] {{ background-color: {PALETTE['accent']} !important; }}

.js-plotly-plot .plotly .bg {{ fill: transparent !important; }}

::-webkit-scrollbar {{ width:6px; height:6px; }}
::-webkit-scrollbar-track {{ background: {PALETTE['bg']}; }}
::-webkit-scrollbar-thumb {{ background: {PALETTE['border']}; border-radius:3px; }}

.stDataFrame {{ border: 1px solid {PALETTE['border']}; border-radius:12px; }}

[data-testid="stFileUploader"] {{ border: 1px dashed {PALETTE['border']}; border-radius:12px; padding:8px; background: {PALETTE['card']}; }}
[data-testid="stFileUploader"] section {{ background: {PALETTE['card']} !important; }}
[data-testid="stFileUploader"] * {{ color: {PALETTE['text']} !important; }}
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFileData"] {{
    background: {PALETTE['bg']} !important;
    border: 1px solid {PALETTE['border']} !important;
    border-radius: 8px !important;
}}
[data-testid="stFileUploaderFile"] svg {{ fill: {PALETTE['subtext']} !important; }}

/* BaseWeb radio circles are drawn with inline styles tied to the active
   theme, not native <input> elements — override the drawn ring/dot directly */
[data-testid="stRadio"] label > div:first-child {{
    border-color: {PALETTE['subtext']} !important;
}}
[data-testid="stRadio"] label > div:first-child > div {{
    background-color: {PALETTE['accent']} !important;
}}
[data-testid="stRadio"] label[data-baseweb="radio"] [aria-checked="true"] ~ div:first-child,
[data-testid="stRadio"] input:checked + div {{
    border-color: {PALETTE['accent']} !important;
}}
</style>
"""


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Expense Analyser",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            f'<div style="font-size:22px;font-weight:700;color:{PALETTE["accent"]};margin-bottom:4px">🔎 Expense Analyser</div>'
            f'<div style="font-size:12px;color:{PALETTE["subtext"]};margin-bottom:20px">Deposit Account Intelligence</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Upload AA Excel File", type=["xlsx", "xls"])

        if uploaded:
            with st.spinner("Parsing & categorising…"):
                data = load_file(uploaded)

            txn = data["transactions"]
            holders = data["holders"]

            if txn.empty:
                st.error("No deposit transactions found.")
                st.stop()

            accounts = []
            summary = data["summary"]

            for _, row in holders.iterrows():
                ref     = str(row.get("linkedAccRef", ""))
                masked  = str(row.get("maskedAccNumber", ""))
                acc_type = str(row.get("type", "SINGLE")).upper()

                bal = 0.0
                if not summary.empty and "linkedAccRef" in summary.columns:
                    sumrow = summary[summary["linkedAccRef"] == ref]
                    if not sumrow.empty:
                        bal = float(sumrow.iloc[0].get("currentBalance", 0) or 0)

                bank = ""
                if not summary.empty and "fipName" in summary.columns:
                    sumrow = summary[summary["linkedAccRef"] == ref]
                    if not sumrow.empty:
                        bank = str(sumrow.iloc[0].get("fipName", ""))

                accounts.append({
                    "ref": ref, "masked": masked,
                    "type": acc_type, "balance": bal, "bank": bank,
                })

            seen = set()
            accounts = [a for a in accounts if a["ref"] not in seen and not seen.add(a["ref"])]

            st.markdown("---")
            st.markdown(f'<div style="color:{PALETTE["subtext"]};font-size:11px;text-transform:uppercase;letter-spacing:0.5px">Navigation</div>', unsafe_allow_html=True)
            pages = ["📊 Overview"] + [f"🏦 {a['bank'] or a['masked']}" for a in accounts]
            sel_page = st.radio("", pages, label_visibility="collapsed")

            st.markdown("---")
            ml_status = "✅ Model loaded" if MODEL_PATH.exists() else "🔄 Auto-training on first load"
            st.markdown(f'<div style="color:{PALETTE["subtext"]};font-size:11px">{ml_status}</div>', unsafe_allow_html=True)
            if MODEL_PATH.exists():
                mtime = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%d %b %Y %H:%M")
                st.markdown(f'<div style="color:{PALETTE["subtext"]};font-size:10px">Last trained: {mtime}</div>', unsafe_allow_html=True)

        else:
            st.info("Upload an Account Aggregator Excel file to get started.")
            st.stop()

    if sel_page == "📊 Overview":
        page_overview(data, accounts)
    else:
        acc_idx = pages.index(sel_page) - 1
        if 0 <= acc_idx < len(accounts):
            page_account(data, accounts[acc_idx])


if __name__ == "__main__":
    main()
