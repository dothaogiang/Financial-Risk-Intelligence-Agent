import streamlit as st
import requests
import re

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Financial Risk Intelligence Agent",
    page_icon="\U0001f3e6",
    layout="wide",
)

st.title("\U0001f3e6 Financial Risk Intelligence Agent")
st.caption("AI Agent phan tich rui ro tai chinh — Credit Scoring + Fraud Detection + Sentiment Analysis")


def extract_risk_from_answer(answer: str) -> dict:
    """Parse risk level va probability tu text tra ve cua agent"""
    answer_upper = answer.upper()

    # Xac dinh risk level
    if any(x in answer_upper for x in ["RUI RO CAO", "HIGH RISK", "MUC DO RUI RO: CAO", "CAO (HIGH)", "TU CHOI"]):
        risk_level = "HIGH"
    elif any(x in answer_upper for x in ["TRUNG BINH", "MEDIUM", "CHAP THUAN CO DIEU KIEN"]):
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    # Tim xac suat vo no
    prob = 0.5
    patterns = [
        r"(\d+\.\d+)%",
        r"xac suat vo no.*?(\d+\.\d+)",
        r"default probability.*?(\d+\.\d+)",
    ]
    for pat in patterns:
        match = re.search(pat, answer, re.IGNORECASE)
        if match:
            val = float(match.group(1))
            prob = val / 100 if val > 1 else val
            break

    return {
        "default_probability": round(prob, 4),
        "risk_level"         : risk_level,
        "is_default"         : risk_level == "HIGH",
        "top_risk_factors"   : [],
    }


def extract_sentiment_from_answer(answer: str) -> dict | None:
    """Parse sentiment neu co trong answer"""
    answer_upper = answer.upper()
    if not any(x in answer_upper for x in ["SENTIMENT", "BEARISH", "BULLISH", "NEUTRAL", "TIN TUC"]):
        return None

    if "BEARISH" in answer_upper or "TIEU CUC" in answer_upper:
        overall = "BEARISH"
        signal  = "\U0001f4c9 BEARISH — Tin tuc tieu cuc"
    elif "BULLISH" in answer_upper or "TICH CUC" in answer_upper:
        overall = "BULLISH"
        signal  = "\U0001f4c8 BULLISH — Tin tuc tich cuc"
    else:
        overall = "NEUTRAL"
        signal  = "\u27a1\ufe0f NEUTRAL — Theo doi them"

    return {
        "overall_sentiment": overall,
        "trading_signal"   : signal,
        "details"          : [],
    }


with st.sidebar:
    st.header("\U0001f4cb Cau hoi mau")
    examples = [
        "Phan tich rui ro tin dung: khach hang 45 tuoi, thu nhap $5000/thang, debt ratio 0.3, su dung 60% han muc the, chua tung tre han, co 2 khoan vay, 1 nha, 2 nguoi phu thuoc.",
        "Phan tich rui ro tin dung: khach hang 25 tuoi, thu nhap $1500/thang, debt ratio 0.8, su dung 95% han muc the, tre han 3 lan, 0 khoan vay, 0 nha, 0 nguoi phu thuoc.",
        "Lay tin tuc moi nhat ve Apple va phan tich sentiment.",
        "Lay thong tin thi truong co phieu MSFT.",
        "Phan tich sentiment: 1. Vietnam banks record profits. 2. Bad debt rises. 3. Rate cut.",
    ]
    for i, ex in enumerate(examples):
        if st.button(f"Vi du {i+1}", key=f"ex_{i}", use_container_width=True):
            st.session_state["question"] = ex

    st.divider()
    st.header("\u2699\ufe0f API Status")
    try:
        res = requests.get(f"{API_URL}/health", timeout=3)
        st.success("\U0001f7e2 API Online") if res.status_code == 200 else st.error("\U0001f534 API Error")
    except:
        st.error("\U0001f534 API Offline")

    st.divider()
    st.header("\U0001f4ca Xuat bao cao PDF")

    # Hien thi risk level hien tai
    if "last_credit" in st.session_state and st.session_state["last_credit"]:
        risk = st.session_state["last_credit"].get("risk_level", "N/A")
        prob = st.session_state["last_credit"].get("default_probability", 0)
        color = "\U0001f534" if risk == "HIGH" else "\U0001f7e1" if risk == "MEDIUM" else "\U0001f7e2"
        st.info(f"{color} Risk: **{risk}** | Prob: **{prob*100:.1f}%**")
    else:
        st.caption("Chua co du lieu phan tich")

    if st.button("\U0001f4e5 Download PDF Report", use_container_width=True):
        if "last_credit" in st.session_state and st.session_state["last_credit"]:
            with st.spinner("Dang tao PDF..."):
                try:
                    payload = {
                        "question"      : st.session_state.get("last_question", ""),
                        "session_id"    : st.session_state.get("last_session_id", "default"),
                        "credit_data"   : st.session_state.get("last_credit"),
                        "fraud_data"    : st.session_state.get("last_fraud"),
                        "sentiment_data": st.session_state.get("last_sentiment"),
                    }
                    res = requests.post(f"{API_URL}/report", json=payload, timeout=30)
                    if res.status_code == 200:
                        st.download_button(
                            label    ="\U0001f4c4 Click de tai PDF",
                            data     =res.content,
                            file_name=f"risk_report_{st.session_state.get('last_session_id','default')}.pdf",
                            mime     ="application/pdf",
                        )
                    else:
                        st.error(f"Loi tao PDF: {res.text}")
                except Exception as e:
                    st.error(f"Loi: {str(e)}")
        else:
            st.warning("Chua co ket qua phan tich. Hay hoi truoc!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Nhap cau hoi phan tich tai chinh...")

if "question" in st.session_state and st.session_state["question"]:
    question = st.session_state["question"]
    st.session_state["question"] = ""

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("\U0001f914 Dang phan tich..."):
            try:
                session_id = f"session-{len(st.session_state.messages)}"
                res = requests.post(
                    f"{API_URL}/analyze",
                    json={"question": question, "session_id": session_id},
                    timeout=120,
                )
                if res.status_code == 200:
                    data   = res.json()
                    answer = data["answer"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                    # Parse va luu risk data vao session
                    st.session_state["last_question"]   = question
                    st.session_state["last_session_id"] = session_id

                    credit_data    = extract_risk_from_answer(answer)
                    sentiment_data = extract_sentiment_from_answer(answer)

                    if credit_data is not None:
                        # Co ket qua phan tich — luu va hien thi badge
                        st.session_state["last_credit"]    = credit_data
                        st.session_state["last_fraud"]     = None
                        st.session_state["last_sentiment"] = sentiment_data
                        risk      = credit_data["risk_level"]
                        prob      = credit_data["default_probability"]
                        color_map = {"HIGH": "\U0001f534", "MEDIUM": "\U0001f7e1", "LOW": "\U0001f7e2"}
                        st.info(f"{color_map.get(risk,'')} **Risk: {risk}** | Default Prob: {prob*100:.1f}% — San sang tao PDF")
                    else:
                        # Agent dang hoi them — khong co ket qua de export PDF
                        st.session_state.pop("last_credit", None)
                        st.caption("\u2139\ufe0f Cung cap du thong tin de nhan ket qua va xuat PDF")

                else:
                    st.error(f"\u274c API Error {res.status_code}: {res.text}")
            except requests.exceptions.ConnectionError:
                st.error("\u274c Khong ket noi duoc API.")
            except Exception as e:
                st.error(f"\u274c Loi: {str(e)}")
