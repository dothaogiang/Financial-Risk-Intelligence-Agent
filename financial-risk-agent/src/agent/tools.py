import json
import yfinance as yf
from langchain_core.tools import tool
from src.models.credit_scorer import predict as credit_predict
from src.models.fraud_detector import predict as fraud_predict


@tool
def credit_scoring_tool(
    revolving_utilization: float,
    age: int,
    late_30_59: int,
    debt_ratio: float,
    monthly_income: float,
    open_credit_lines: int,
    times_90_days_late: int,
    real_estate_loans: int,
    late_60_89: int,
    dependents: int,
) -> str:
    """
    Đánh giá rủi ro tín dụng và khả năng vỡ nợ của một khách hàng.
    Dùng khi cần phân tích creditworthiness, credit score, loan approval.

    Args:
        revolving_utilization: Tỷ lệ sử dụng hạn mức tín dụng (0-1)
        age: Tuổi khách hàng
        late_30_59: Số lần trễ hạn 30-59 ngày
        debt_ratio: Tỷ lệ nợ trên thu nhập
        monthly_income: Thu nhập hàng tháng (USD)
        open_credit_lines: Số dòng tín dụng đang mở
        times_90_days_late: Số lần trễ hạn trên 90 ngày
        real_estate_loans: Số khoản vay bất động sản
        late_60_89: Số lần trễ hạn 60-89 ngày
        dependents: Số người phụ thuộc
    """
    input_data = {
        "RevolvingUtilizationOfUnsecuredLines": revolving_utilization,
        "age"                                 : age,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
        "DebtRatio"                           : debt_ratio,
        "MonthlyIncome"                       : monthly_income,
        "NumberOfOpenCreditLinesAndLoans"     : open_credit_lines,
        "NumberOfTimes90DaysLate"             : times_90_days_late,
        "NumberRealEstateLoansOrLines"        : real_estate_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
        "NumberOfDependents"                  : dependents,
    }
    result = credit_predict(input_data)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def fraud_detection_tool(
    amount: float,
    v1: float, v2: float, v3: float, v4: float, v5: float,
    v6: float, v7: float, v8: float, v9: float, v10: float,
    v11: float, v12: float, v13: float, v14: float, v15: float,
    v16: float, v17: float, v18: float, v19: float, v20: float,
    v21: float, v22: float, v23: float, v24: float, v25: float,
    v26: float, v27: float, v28: float,
    hour: int = 12,
) -> str:
    """
    Phát hiện giao dịch gian lận (fraud detection).
    Dùng khi cần kiểm tra một giao dịch có phải fraud không.

    Args:
        amount: Số tiền giao dịch (USD)
        v1..v28: PCA features của giao dịch
        hour: Giờ thực hiện giao dịch (0-23)
    """
    input_data = {
        "Amount": amount, "Hour": hour,
        "V1": v1,   "V2": v2,   "V3": v3,   "V4": v4,
        "V5": v5,   "V6": v6,   "V7": v7,   "V8": v8,
        "V9": v9,   "V10": v10, "V11": v11, "V12": v12,
        "V13": v13, "V14": v14, "V15": v15, "V16": v16,
        "V17": v17, "V18": v18, "V19": v19, "V20": v20,
        "V21": v21, "V22": v22, "V23": v23, "V24": v24,
        "V25": v25, "V26": v26, "V27": v27, "V28": v28,
    }
    result = fraud_predict(input_data)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def market_data_tool(ticker: str, period: str = "1mo") -> str:
    """
    Lấy dữ liệu thị trường chứng khoán và phân tích cơ bản.
    Dùng khi cần xem giá cổ phiếu, P/E ratio, market cap, volume.

    Args:
        ticker: Mã cổ phiếu (VD: AAPL, MSFT, VNM.VN)
        period: Khoảng thời gian (1d, 5d, 1mo, 3mo, 6mo, 1y)
    """
    try:
        stock = yf.Ticker(ticker)
        info  = stock.info
        hist  = stock.history(period=period)

        if hist.empty:
            return json.dumps({"error": f"Không tìm thấy dữ liệu cho {ticker}"})

        current_price = hist["Close"].iloc[-1]
        price_change  = (hist["Close"].iloc[-1] - hist["Close"].iloc[0]) / hist["Close"].iloc[0]
        avg_volume    = hist["Volume"].mean()

        result = {
            "ticker"           : ticker,
            "company_name"     : info.get("longName", "N/A"),
            "current_price"    : round(float(current_price), 2),
            "price_change_pct" : round(float(price_change) * 100, 2),
            "period"           : period,
            "avg_volume"       : int(avg_volume),
            "market_cap"       : info.get("marketCap", "N/A"),
            "pe_ratio"         : info.get("trailingPE", "N/A"),
            "52w_high"         : info.get("fiftyTwoWeekHigh", "N/A"),
            "52w_low"          : info.get("fiftyTwoWeekLow", "N/A"),
            "sector"           : info.get("sector", "N/A"),
            "summary"          : info.get("longBusinessSummary", "")[:300],
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def financial_risk_summary_tool(
    credit_score_result: str,
    fraud_result: str,
    market_context: str = "",
) -> str:
    """
    Tổng hợp toàn bộ phân tích rủi ro tài chính thành báo cáo.
    Dùng sau khi đã có kết quả từ credit_scoring_tool và fraud_detection_tool.

    Args:
        credit_score_result: JSON kết quả từ credit_scoring_tool
        fraud_result: JSON kết quả từ fraud_detection_tool
        market_context: Thông tin thị trường bổ sung (optional)
    """
    credit = json.loads(credit_score_result)
    fraud  = json.loads(fraud_result)

    overall_risk = "HIGH"
    if credit["risk_level"] == "LOW" and not fraud["is_fraud"]:
        overall_risk = "LOW"
    elif credit["risk_level"] == "MEDIUM" and not fraud["is_fraud"]:
        overall_risk = "MEDIUM"

    summary = {
        "overall_risk_level"  : overall_risk,
        "credit_assessment"   : {
            "default_probability": credit["default_probability"],
            "risk_level"         : credit["risk_level"],
            "top_risk_factors"   : credit["top_risk_factors"],
        },
        "fraud_assessment": {
            "fraud_probability": fraud["fraud_probability"],
            "is_fraud"         : fraud["is_fraud"],
            "risk_level"       : fraud["risk_level"],
        },
        "recommendation": (
            "🚨 TỪ CHỐI — Rủi ro cao" if overall_risk == "HIGH"
            else "⚠️  XEM XÉT KỸ — Cần thêm thông tin" if overall_risk == "MEDIUM"
            else "✅ CHẤP THUẬN — Rủi ro thấp"
        ),
        "market_context": market_context,
    }
    return json.dumps(summary, ensure_ascii=False, indent=2)



@tool
def sentiment_analysis_tool(headlines: list[str]) -> str:
    """
    Phân tích sentiment tin tức tài chính bằng FinBERT.
    Dùng khi cần đánh giá thị trường qua tin tức, xác định tín hiệu mua/bán.

    Args:
        headlines: Danh sách tiêu đề tin tức tài chính (tối đa 10 tin)
    """
    from src.models.sentiment_analyzer import predict
    result = predict(headlines[:10])
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def news_sentiment_tool(query: str, num_articles: int = 5) -> str:
    """
    Lấy tin tức tài chính realtime và phân tích sentiment bằng FinBERT.
    Dùng khi cần biết sentiment thị trường hiện tại về một công ty, cổ phiếu, hoặc chủ đề tài chính.

    Args:
        query: Từ khóa tìm kiếm (VD: "Apple stock", "Vietnam bank", "Fed interest rate")
        num_articles: Số lượng bài báo cần phân tích (mặc định 5, tối đa 10)
    """
    import os
    import requests
    from src.models.sentiment_analyzer import predict

    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        return json.dumps({"error": "NEWS_API_KEY chưa được cấu hình"})

    # Lấy tin tức từ NewsAPI
    url = "https://newsapi.org/v2/everything"
    params = {
        "q"        : query,
        "language" : "en",
        "sortBy"   : "publishedAt",
        "pageSize" : min(num_articles, 10),
        "apiKey"   : api_key,
    }

    try:
        res      = requests.get(url, params=params, timeout=10)
        articles = res.json().get("articles", [])

        if not articles:
            return json.dumps({"error": f"Không tìm thấy tin tức về: {query}"})

        headlines = [
            f"{a['title']} - {a.get('description', '')[:100]}"
            for a in articles
            if a.get("title")
        ]

        # Phân tích sentiment
        sentiment_result = predict(headlines)

        # Thêm metadata bài báo
        sentiment_result["query"]    = query
        sentiment_result["articles"] = [
            {
                "title"      : a["title"],
                "source"     : a["source"]["name"],
                "publishedAt": a["publishedAt"],
                "url"        : a["url"],
            }
            for a in articles[:num_articles]
        ]

        return json.dumps(sentiment_result, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})

# Export tất cả tools
ALL_TOOLS = [
    credit_scoring_tool,
    fraud_detection_tool,
    market_data_tool,
    financial_risk_summary_tool,
    sentiment_analysis_tool,
    news_sentiment_tool,
]