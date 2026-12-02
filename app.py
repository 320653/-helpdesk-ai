
from pathlib import Path
import io

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F4F7FC;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main title */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #142B4A;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 16px;
    color: #64748B;
    margin-bottom: 25px;
}

/* Header banner */
.hero {
    background: linear-gradient(120deg, #142B4A, #2563EB);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h2 {
    color: white;
    font-size: 27px;
    margin-bottom: 8px;
}

.hero p {
    color: #E0EAFF;
    font-size: 15px;
    margin-bottom: 0;
}

/* Section headings */
.section-title {
    color: #142B4A;
    font-size: 23px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Metric cards */
.metric-card {
    background-color: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    min-height: 125px;
}

.metric-label {
    color: #64748B;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #142B4A;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

/* Classification result */
.result-card {
    background-color: #EAF2FF;
    border: 1px solid #BBD2FF;
    border-radius: 14px;
    padding: 24px;
    margin-top: 20px;
}

.result-label {
    color: #475569;
    font-size: 14px;
    font-weight: 600;
}

.result-value {
    color: #1D4ED8;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

/* Information cards */
.info-card {
    background-color: white;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 20px;
    min-height: 145px;
}

.info-card h4 {
    color: #1E3A5F;
    margin-bottom: 10px;
    font-size: 17px;
}

.info-card p {
    color: #64748B;
    font-size: 14px;
}

/* Example request cards */
.example-card {
    background-color: white;
    border-left: 5px solid #3B82F6;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 12px;
    color: #334155;
}

/* Buttons */
.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 700;
    min-height: 48px;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

/* Text area */
.stTextArea textarea {
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    background-color: white;
    color: #142B4A;
    font-size: 15px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 12px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 25px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="main-title">🎧 HelpDesk AI</div>
<div class="subtitle">
    Intelligent Support Request Classification Dashboard
</div>

<div class="hero">
    <h2>Welcome to HelpDesk AI</h2>
    <p>
        An AI-powered help desk prototype that automatically
        classifies support requests into Technology, Billing,
        or Account Access.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# DATASET CONFIGURATION
# ==================================================

DATA_PATH = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


# ==================================================
# LOAD DATASET
# ==================================================

@st.cache_data
def load_dataset(csv_contents):
    return pd.read_csv(io.StringIO(csv_contents))


if not DATA_PATH.exists():

    st.error(
        "⚠️ The tickets.csv file was not found. "
        "Please place it in the same folder as app.py."
    )

    st.stop()


try:

    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_dataset(csv_contents)

except Exception:

    st.error(
        "Unable to read tickets.csv. "
        "Please check that your CSV file is valid."
    )

    st.stop()


# ==================================================
# VALIDATE DATASET
# ==================================================

required_columns = {"request", "category"}

if not required_columns.issubset(df.columns):

    st.error(
        "Invalid dataset: The CSV must contain "
        "request and category columns."
    )

    st.stop()


if df["request"].isna().any() or df["category"].isna().any():

    st.error(
        "Invalid dataset: Missing values were found. "
        "Please check your CSV file."
    )

    st.stop()


if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):

    st.error(
        "Invalid dataset: Blank requests or categories were found."
    )

    st.stop()


df["request"] = df["request"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()

actual_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or actual_counts != EXPECTED_COUNTS:

    st.error(
        "Invalid dataset: Expected exactly 90 requests, "
        "with 30 Technology, 30 Billing, and "
        "30 Account Access examples."
    )

    st.stop()


# ==================================================
# MODEL TRAINING AND EVALUATION
# ==================================================

@st.cache_data
def train_and_evaluate(csv_contents):

    data = pd.read_csv(io.StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer()
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_and_evaluate(
    csv_contents
)


# ==================================================
# DASHBOARD METRICS
# ==================================================

st.markdown(
    '<div class="section-title">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

metrics = [
    ("Total Requests", "90", "📋"),
    ("Technology", "30", "💻"),
    ("Billing", "30", "💳"),
    ("Account Access", "30", "🔐")
]

for col, (label, value, emoji) in zip(
    [col1, col2, col3, col4],
    metrics
):

    with col:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{emoji} {label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# DATASET SUMMARY
# ==================================================

st.markdown(
    '<div class="section-title">📁 Dataset Summary</div>',
    unsafe_allow_html=True
)

dataset_summary = pd.DataFrame({
    "Support Category": [
        "Technology",
        "Billing",
        "Account Access"
    ],
    "Number of Requests": [30, 30, 30],
    "Percentage": ["33.3%", "33.3%", "33.3%"]
})

st.dataframe(
    dataset_summary,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# MODEL PERFORMANCE
# ==================================================

st.markdown(
    '<div class="section-title">🤖 Machine Learning Performance</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🎯 Test Accuracy</div>
        <div class="metric-value">{accuracy * 100:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🧪 Test Examples</div>
        <div class="metric-value">{test_examples}</div>
    </div>
    """, unsafe_allow_html=True)


st.info(
    "Accuracy measures performance on fictional test data. "
    "It does not represent confidence in an individual prediction."
)


# ==================================================
# REQUEST CLASSIFICATION
# ==================================================

st.markdown(
    '<div class="section-title">📝 Classify a Support Request</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a support request below and let the AI predict "
    "the appropriate support category."
)

user_request = st.text_area(
    "Support Request",
    height=160,
    placeholder=(
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications..."
    )
)

if st.button(
    "🔍 Classify Request",
    type="primary",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]

        category_details = {
            "Technology": ("💻", "Computer problems, crashes, or slow devices."),
            "Billing": ("💳", "Charges, invoices, or refunds."),
            "Account Access": ("🔐", "Passwords, sign-in, or account recovery.")
        }

        emoji, description = category_details[prediction]

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">PREDICTED SUPPORT CATEGORY</div>
            <div class="result-value">{emoji} {prediction}</div>
            <p style="color:#475569; margin-top:10px;">
                {description}
            </p>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# EXAMPLE REQUESTS
# ==================================================

st.markdown(
    '<div class="section-title">💡 Example Support Requests</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

examples = [
    (
        col1,
        "💻 Technology",
        "My computer crashes whenever I open several applications."
    ),
    (
        col2,
        "💳 Billing",
        "I was charged twice for my monthly subscription."
    ),
    (
        col3,
        "🔐 Account Access",
        "I forgot my password and cannot sign in."
    )
]

for col, title, request in examples:

    with col:

        st.markdown(f"""
        <div class="info-card">
            <h4>{title}</h4>
            <p>{request}</p>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# HOW IT WORKS
# ==================================================

st.markdown(
    '<div class="section-title">⚙️ How It Works</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
        <h4>1. Dataset Preparation</h4>
        <p>
            The application loads 90 fictional support requests
            from the existing tickets.csv file.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>2. Text Processing</h4>
        <p>
            TF-IDF converts text into numerical features
            that the machine learning model can understand.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>3. Model Training</h4>
        <p>
            Logistic Regression learns patterns from the
            training examples and their categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
        <h4>4. Model Evaluation</h4>
        <p>
            The model is evaluated using separate test data
            that was not used during training.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>5. Request Classification</h4>
        <p>
            New support requests are classified into
            Technology, Billing, or Account Access.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# FOOTER AND DISCLAIMER
# ==================================================

st.divider()

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)

st.markdown("""
<div class="footer">
    HelpDesk AI | Beginner Machine Learning Project<br>
    Built with Streamlit, Pandas and Scikit-learn
</div>
""", unsafe_allow_html=True)

st.caption(
    "User requests are processed in memory and are not saved "
    "or sent to external services by this application."
)
