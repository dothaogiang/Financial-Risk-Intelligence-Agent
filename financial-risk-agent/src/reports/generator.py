import json
from datetime import datetime
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML

TEMPLATE_DIR = Path("src/reports/templates")
OUTPUT_DIR   = Path("data/reports")


def generate_pdf(
    session_id      : str,
    credit_result   : dict = None,
    fraud_result    : dict = None,
    sentiment_result: dict = None,
    output_path     : str  = None,
) -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Xác định overall risk
    risks = []
    if credit_result:
        risks.append(credit_result.get("risk_level", "LOW"))
    if fraud_result:
        risks.append(fraud_result.get("risk_level", "LOW"))

    overall_risk = (
        "HIGH"   if "HIGH"   in risks else
        "MEDIUM" if "MEDIUM" in risks else
        "LOW"
    )

    # Recommendation
    rec_map = {
        "HIGH"  : ("🚨 TỪ CHỐI",          "REJECT",  "Rủi ro quá cao, không nên cấp tín dụng."),
        "MEDIUM": ("⚠️ XEM XÉT KỸ",       "REVIEW",  "Cần thêm thông tin trước khi quyết định."),
        "LOW"   : ("✅ CHẤP THUẬN",        "APPROVE", "Hồ sơ tốt, có thể cấp tín dụng."),
    }
    recommendation, rec_class, rec_detail = rec_map[overall_risk]

    # Render HTML
    env      = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))
    template = env.get_template("risk_report.html")
    html_str = template.render(
        report_date    = datetime.now().strftime("%d/%m/%Y %H:%M"),
        session_id     = session_id,
        overall_risk   = overall_risk,
        credit         = credit_result,
        fraud          = fraud_result,
        sentiment      = sentiment_result,
        recommendation = recommendation,
        rec_class      = rec_class,
        rec_detail     = rec_detail,
    )

    # Xuất PDF
    if not output_path:
        ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(OUTPUT_DIR / f"risk_report_{session_id}_{ts}.pdf")

    HTML(string=html_str, base_url=".").write_pdf(output_path)
    print(f"✅ PDF saved → {output_path}")
    return output_path


if __name__ == "__main__":
    # Test với data mẫu
    credit = {
        "default_probability": 0.353,
        "risk_level"         : "MEDIUM",
        "top_risk_factors"   : [
            {"feature": "RevolvingUtilizationOfUnsecuredLines", "impact": 0.8234},
            {"feature": "total_late_payments",                  "impact": -0.3421},
            {"feature": "age",                                  "impact": -0.2156},
        ],
    }
    fraud = {
        "fraud_probability": 0.02,
        "is_fraud"         : False,
        "risk_level"       : "LOW",
    }
    sentiment = {
        "overall_sentiment": "BEARISH",
        "trading_signal"   : "📉 BEARISH — Tin tức tiêu cực",
        "details"          : [
            {"text": "Vietnam banks report record profits", "sentiment": "POSITIVE", "confidence": 0.94},
            {"text": "Bad debt ratio rises to 3.5%",       "sentiment": "NEGATIVE", "confidence": 0.89},
        ],
    }

    path = generate_pdf(
        session_id       = "test-001",
        credit_result    = credit,
        fraud_result     = fraud,
        sentiment_result = sentiment,
    )
    print(f"Report: {path}")