"""FraudShield AI - role-based fraud monitoring platform (Admin / Sender / Receiver)."""
import random
import threading
from datetime import datetime

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.stApp{background:radial-gradient(circle at 15% 0%,#14213d 0%,#0b1020 55%);color:#e2e8f0}
header[data-testid="stHeader"]{background:transparent}
.hero{padding:24px 28px;border-radius:20px;margin-bottom:16px;
 background:linear-gradient(120deg,rgba(59,130,246,.25),rgba(168,85,247,.20));border:1px solid rgba(148,163,184,.25)}
.hero h1{margin:0;font-size:2.2rem;font-weight:800;color:#fff}
.hero p{margin:4px 0 0;color:#94a3b8}
.card{padding:16px 18px;border-radius:16px;background:rgba(30,41,59,.65);border:1px solid rgba(148,163,184,.2);margin-bottom:10px}
.kpi{font-size:1.9rem;font-weight:800;color:#fff;line-height:1.1}
.kpi-l{color:#94a3b8;font-size:.8rem;text-transform:uppercase;letter-spacing:.06em}
.badge{display:inline-block;padding:6px 16px;border-radius:999px;font-weight:700}
.low{background:#052e1b;color:#4ade80;border:1px solid #16a34a}
.med{background:#3a2a05;color:#fbbf24;border:1px solid #d97706}
.high{background:#3b0a0a;color:#f87171;border:1px solid #dc2626}
.alert{padding:12px 16px;border-radius:12px;background:#3b0a0a;border:1px solid #dc2626;color:#fecaca;margin-bottom:10px}
.stButton>button{border-radius:10px;font-weight:700}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ model + shared store
LOW_T, HIGH_T = 0.25, 0.70
FEATURES = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
USERS = {
    "admin": {"password": "admin123", "role": "Admin", "name": "Fraud Analyst"},
    "sender": {"password": "sender123", "role": "Sender", "name": "Ali Khan"},
    "receiver": {"password": "receiver123", "role": "Receiver", "name": "Sara Ahmed"},
}
INITIAL_BALANCES = {"sender": 200000.0, "receiver": 50000.0}


@st.cache_resource
def load_model():
    return joblib.load("fraud_detection_pipeline.pkl")


@st.cache_resource
def get_store():
    # Shared across every browser session of this server process (enables the live admin view).
    return {"lock": threading.Lock(), "bal": dict(INITIAL_BALANCES), "tx": [], "n": 0, "auto": False, "fraud_rate": 0.15}


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the model file: {e}")
    st.stop()
S = get_store()


def add_features(df):
    df = df.copy()
    df["balanceDiffOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
    return df


def tier(p):
    return ("LOW", "low") if p < LOW_T else (("MEDIUM", "med") if p < HIGH_T else ("HIGH", "high"))


def red_flags(typ, amt, ob, od):
    f = []
    if typ in ("TRANSFER", "CASH_OUT"):
        f.append(f"{typ} is a high-risk transaction category")
    if ob > 0 and amt >= ob:
        f.append("Sender account is fully emptied by this transaction")
    if typ in ("TRANSFER", "CASH_OUT") and od == 0:
        f.append("Destination account has a zero balance (new or mule-like account)")
    return f


def apply_balances(t):
    """Settle a transaction between the two demo accounts. Simulated accounts are ignored."""
    b = S["bal"]
    if t["from"] in b and t["to"] in b:
        if b[t["from"]] < t["amount"]:
            return False
        b[t["from"]] -= t["amount"]
        b[t["to"]] += t["amount"]
    return True


def process(frm, to, typ, amt, ob, od):
    """Score a transaction BEFORE settlement and apply the risk policy."""
    row = {"type": typ, "amount": amt, "oldbalanceOrg": ob, "newbalanceOrig": ob - amt,
           "oldbalanceDest": od, "newbalanceDest": od}  # destination balance unchanged at scoring time
    p = float(model.predict_proba(add_features(pd.DataFrame([row])))[0][1])
    lvl, _ = tier(p)
    status = {"LOW": "COMPLETED", "MEDIUM": "PENDING REVIEW", "HIGH": "BLOCKED"}[lvl]
    with S["lock"]:
        S["n"] += 1
        t = {"id": f"TX-{S['n']:04d}", "time": datetime.now().strftime("%H:%M:%S"), "from": frm, "to": to,
             "type": typ, "amount": amt, "prob": p, "level": lvl, "status": status,
             "flags": red_flags(typ, amt, ob, od)}
        if status == "COMPLETED":
            apply_balances(t)
        S["tx"].append(t)
    return t


def resolve(tid, approve):
    with S["lock"]:
        for t in S["tx"]:
            if t["id"] == tid and t["status"] == "PENDING REVIEW":
                ok = approve and apply_balances(t)
                t["status"] = "COMPLETED (APPROVED)" if ok else "REJECTED"


def simulate(n=10):
    for _ in range(n):
        bal = random.choice([30000, 80000, 150000, 400000, 900000])
        if random.random() < 0.3:
            process(f"SIM-{random.randint(1000, 9999)}", f"SIM-{random.randint(1000, 9999)}", "TRANSFER", float(bal), float(bal), 0.0)
        else:
            process(f"SIM-{random.randint(1000, 9999)}", f"SIM-{random.randint(1000, 9999)}",
                    random.choice(["PAYMENT", "PAYMENT", "CASH_OUT", "TRANSFER"]),
                    round(bal * random.uniform(0.02, 0.4), 2), float(bal), float(random.choice([0, 25000, 120000, 300000])))


def auto_tick():
    """Background-style traffic: normal Sender<->Receiver payments with occasional injected fraud attempts."""
    if not S["auto"] or random.random() > 0.6:
        return
    b = S["bal"]
    if b["sender"] < 5000 and b["receiver"] < 5000:
        with S["lock"]:
            b["sender"] += 200000.0  # simulated salary / top-up so the demo never runs dry
    if random.random() < S["fraud_rate"]:
        # Account-takeover style attack: a victim account is drained to a brand-new mule account.
        victim = random.choice(["sender", "receiver"])
        if b[victim] >= 1000:
            process(victim, f"MULE-{random.randint(1000, 9999)}", "TRANSFER", float(b[victim]), float(b[victim]), 0.0)
            return
    frm, to = ("sender", "receiver") if b["sender"] >= b["receiver"] else ("receiver", "sender")
    if b[frm] < 1000:
        return
    amt = round(b[frm] * random.uniform(0.01, 0.08), 2)
    process(frm, to, random.choice(["TRANSFER", "PAYMENT"]), amt, float(b[frm]), float(b[to]))


def reset_demo():
    with S["lock"]:
        S["bal"] = dict(INITIAL_BALANCES)
        S["tx"].clear()
        S["n"] = 0


def gauge(p):
    c = "#22c55e" if p < LOW_T else "#f59e0b" if p < HIGH_T else "#ef4444"
    fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"color": "white"}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": c}, "bgcolor": "rgba(0,0,0,0)",
               "steps": [{"range": [0, 25], "color": "rgba(34,197,94,.15)"}, {"range": [25, 70], "color": "rgba(245,158,11,.15)"},
                         {"range": [70, 100], "color": "rgba(239,68,68,.15)"}]}))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", font={"color": "white"})
    return fig


def kpi(col, label, value):
    col.markdown(f'<div class="card"><div class="kpi-l">{label}</div><div class="kpi">{value}</div></div>', unsafe_allow_html=True)


def tx_frame(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["risk %"] = (df["prob"] * 100).round(1)
    return df[["time", "id", "from", "to", "type", "amount", "risk %", "level", "status"]].iloc[::-1]


def hero(sub):
    st.markdown(f'<div class="hero"><h1>🛡️ FraudShield AI</h1><p>{sub}</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ login
if "user" not in st.session_state:
    hero("Real-time financial fraud detection and risk monitoring platform")
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        with st.form("login"):
            u = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", use_container_width=True):
                if u in USERS and USERS[u]["password"] == pw:
                    st.session_state.user = u
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
        st.markdown('<div class="card"><div class="kpi-l">Demo accounts</div>'
                    'admin / admin123<br>sender / sender123<br>receiver / receiver123</div>', unsafe_allow_html=True)
    st.stop()

me = st.session_state.user
info = USERS[me]
with st.sidebar:
    st.markdown(f"### {info['name']}")
    st.caption(f"Role: {info['role']}")
    if st.button("Sign out", use_container_width=True):
        del st.session_state["user"]
        st.rerun()

# ------------------------------------------------------------------ SENDER
if info["role"] == "Sender":
    hero("Sender portal - send money securely with real-time fraud screening")
    bal = S["bal"]["sender"]
    c1, c2 = st.columns([1, 1.2])
    with c1:
        kpi(st, "Available balance", f"{bal:,.2f}")
        st.session_state.setdefault("amt", 0.0)
        st.session_state.amt = min(float(st.session_state.amt), float(bal))
        typ = st.selectbox("Transaction type", ["TRANSFER", "CASH_OUT", "PAYMENT"])
        st.text_input("Recipient", value="Sara Ahmed (receiver)", disabled=True)
        st.number_input("Amount", min_value=0.0, max_value=float(bal), step=1000.0, key="amt")
        st.button("Use full balance", on_click=lambda: st.session_state.update(amt=float(S["bal"]["sender"])))
        if st.button("Send money", type="primary", use_container_width=True):
            if st.session_state.amt <= 0:
                st.warning("Enter an amount greater than zero.")
            else:
                st.session_state.last = process("sender", "receiver", typ, float(st.session_state.amt), bal, S["bal"]["receiver"])
                st.rerun()
    with c2:
        t = st.session_state.get("last")
        if t:
            lvl, css = tier(t["prob"])
            st.plotly_chart(gauge(t["prob"]), use_container_width=True)
            st.markdown(f'<div style="text-align:center"><span class="badge {css}">{lvl} RISK</span> &nbsp; '
                        f'<b>{t["status"]}</b></div>', unsafe_allow_html=True)
            msg = {"COMPLETED": "Your transfer was completed.",
                   "PENDING REVIEW": "Your transfer is on hold for security review by the fraud team.",
                   "BLOCKED": "Your transfer was blocked because it matched a high-risk fraud pattern."}[t["status"]]
            st.info(msg)
    st.markdown("#### My transactions")

    @st.fragment(run_every=3)
    def sender_history():
        st.dataframe(tx_frame([t for t in S["tx"] if "sender" in (t["from"], t["to"])]), use_container_width=True, hide_index=True)
    sender_history()

# ------------------------------------------------------------------ RECEIVER
elif info["role"] == "Receiver":
    hero("Receiver portal - incoming funds update in real time")

    @st.fragment(run_every=2)
    def receiver_view():
        kpi(st, "Account balance", f"{S['bal']['receiver']:,.2f}")
        st.markdown("#### Account activity")
        rows = [t for t in S["tx"] if "receiver" in (t["from"], t["to"]) and t["status"].startswith("COMPLETED")]
        df = tx_frame(rows)
        st.dataframe(df[["time", "id", "from", "to", "type", "amount", "status"]] if not df.empty else df,
                     use_container_width=True, hide_index=True)
    receiver_view()

# ------------------------------------------------------------------ ADMIN
else:
    hero("Admin console - live fraud monitoring, alerts and case review")
    tab1, tab2, tab3 = st.tabs(["🔴 Live Monitor", "📂 Batch CSV Analysis", "📈 Model Performance"])

    with tab1:
        a, b, c, d = st.columns([1.2, 1.2, 1.2, 1.6])
        a.toggle("Auto traffic (Sender ⇄ Receiver)", value=S["auto"], key="auto_sw",
                 on_change=lambda: S.update(auto=st.session_state.auto_sw))
        S["fraud_rate"] = d.slider("Injected fraud rate", 0.0, 0.5, S["fraud_rate"], 0.05)
        b.button("▶ Burst of 10 random tx", on_click=simulate, use_container_width=True)
        c.button("↺ Reset demo", on_click=reset_demo, use_container_width=True)

        @st.fragment(run_every=2)
        def live():
            auto_tick()
            tx = list(S["tx"])
            k = st.columns(5)
            kpi(k[0], "Transactions", len(tx))
            kpi(k[1], "Blocked (high risk)", sum(t["status"] == "BLOCKED" for t in tx))
            kpi(k[2], "Pending review", sum(t["status"] == "PENDING REVIEW" for t in tx))
            kpi(k[3], "Completed", sum(t["status"].startswith("COMPLETED") for t in tx))
            kpi(k[4], "Value blocked", f"{sum(t['amount'] for t in tx if t['status'] == 'BLOCKED'):,.0f}")
            alerts = [t for t in tx if t["level"] == "HIGH"][-3:]
            for t in reversed(alerts):
                st.markdown(f'<div class="alert">🚨 <b>{t["id"]}</b> - {t["type"]} of {t["amount"]:,.0f} from {t["from"]} '
                            f'to {t["to"]} - fraud probability {t["prob"]*100:.1f}% - {t["status"]}</div>', unsafe_allow_html=True)
            if not tx:
                st.info("Waiting for transactions. Send one from the Sender account or run the traffic simulation.")
                return
            last = tx[-40:]
            col = {"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"}
            fig = go.Figure(go.Bar(x=[t["id"] for t in last], y=[t["prob"] * 100 for t in last],
                                   marker_color=[col[t["level"]] for t in last]))
            fig.update_layout(title="Fraud probability - latest transactions (%)", height=280, paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font_color="white", margin=dict(t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            pend = [t for t in tx if t["status"] == "PENDING REVIEW"]
            if pend:
                st.markdown("#### Cases awaiting review")
                for t in pend:
                    c = st.columns([3, 1, 1])
                    c[0].markdown(f"**{t['id']}** - {t['type']} {t['amount']:,.0f} - {t['from']} → {t['to']} - "
                                  f"risk {t['prob']*100:.1f}%")
                    c[1].button("Approve", key=f"ap{t['id']}", on_click=resolve, args=(t["id"], True))
                    c[2].button("Reject", key=f"rj{t['id']}", on_click=resolve, args=(t["id"], False))
            st.markdown("#### Live transaction feed")
            st.dataframe(tx_frame(tx), use_container_width=True, hide_index=True)
        live()

    with tab2:
        st.markdown("Upload a CSV containing: `" + "`, `".join(FEATURES) + "`")
        st.download_button("⬇️ Sample CSV", pd.DataFrame(
            [["PAYMENT", 1864, 21249, 19385, 0, 0], ["TRANSFER", 181000, 181000, 0, 0, 0]], columns=FEATURES
        ).to_csv(index=False), "sample_transactions.csv")
        up = st.file_uploader("Upload CSV", type="csv")
        if up:
            df = pd.read_csv(up).head(200000)
            miss = [c for c in FEATURES if c not in df.columns]
            if miss:
                st.error(f"Missing columns: {miss}")
            else:
                df["fraud_probability"] = model.predict_proba(add_features(df[FEATURES]))[:, 1]
                df["risk_level"] = df["fraud_probability"].apply(lambda x: tier(x)[0])
                cnt = df["risk_level"].value_counts()
                k = st.columns(4)
                kpi(k[0], "Transactions", f"{len(df):,}")
                for i, L in enumerate(["HIGH", "MEDIUM", "LOW"], 1):
                    kpi(k[i], f"{L.title()} risk", f"{cnt.get(L, 0):,}")
                pie = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.55,
                                       marker=dict(colors=[{"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"}[i] for i in cnt.index])))
                pie.update_layout(title="Risk distribution", paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=300)
                st.plotly_chart(pie, use_container_width=True)
                st.dataframe(df.sort_values("fraud_probability", ascending=False).head(100), use_container_width=True)
                st.download_button("⬇️ Download report", df.to_csv(index=False), "fraud_report.csv")

    with tab3:
        st.markdown("Hold-out test set: 1,908,786 transactions (2,464 fraudulent) - random stratified 70/30 split.")
        k = st.columns(4)
        for c, (l, v) in zip(k, [("RF precision (fraud)", "88%"), ("RF recall (fraud)", "89%"), ("RF F1 (fraud)", "0.89"), ("RF accuracy", "99.97%")]):
            kpi(c, l, v)
        fig = go.Figure()
        fig.add_bar(name="Logistic Regression", x=["Precision", "Recall", "F1"], y=[0.02, 0.94, 0.04], marker_color="#64748b")
        fig.add_bar(name="Random Forest", x=["Precision", "Recall", "F1"], y=[0.88, 0.89, 0.89], marker_color="#3b82f6")
        fig.update_layout(barmode="group", title="Fraud-class metrics: Logistic Regression vs Random Forest", height=330,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig, use_container_width=True)
        m = st.columns(2)
        m[0].markdown("**Logistic Regression:** 2,314 caught - 150 missed - **100,343 false alarms**")
        m[1].markdown("**Random Forest:** 2,200 caught - 264 missed - **302 false alarms**")
        st.caption("Class imbalance (0.13% fraud) handled with class_weight='balanced'.")
