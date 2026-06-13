import json
from pathlib import Path
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "ProsusAI/finbert"
_pipeline  = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        print("📥 Loading FinBERT model (lần đầu ~1 phút)...")
        _pipeline = pipeline(
            "text-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            top_k=None,
        )
        print("✅ FinBERT loaded!")
    return _pipeline


def analyze(texts: list[str]) -> list[dict]:
    """
    Phân tích sentiment danh sách tin tức tài chính.
    Trả về: positive/negative/neutral + confidence score
    """
    pipe    = get_pipeline()
    results = pipe(texts, truncation=True, max_length=512)

    output = []
    for text, scores in zip(texts, results):
        best       = max(scores, key=lambda x: x["score"])
        score_map  = {s["label"]: round(s["score"], 4) for s in scores}
        output.append({
            "text"      : text[:100] + "..." if len(text) > 100 else text,
            "sentiment" : best["label"].upper(),
            "confidence": round(best["score"], 4),
            "scores"    : score_map,
            "signal"    : (
                "BUY"  if best["label"] == "positive" and best["score"] > 0.7 else
                "SELL" if best["label"] == "negative" and best["score"] > 0.7 else
                "HOLD"
            ),
        })
    return output


def predict(texts: list[str]) -> dict:
    """Dùng cho LangGraph tool"""
    results = analyze(texts)

    sentiments  = [r["sentiment"] for r in results]
    pos_count   = sentiments.count("POSITIVE")
    neg_count   = sentiments.count("NEGATIVE")
    neu_count   = sentiments.count("NEUTRAL")

    overall = (
        "BULLISH"  if pos_count > neg_count and pos_count > neu_count else
        "BEARISH"  if neg_count > pos_count and neg_count > neu_count else
        "NEUTRAL"
    )

    return {
        "overall_sentiment": overall,
        "summary": {
            "positive": pos_count,
            "negative": neg_count,
            "neutral" : neu_count,
        },
        "details"          : results,
        "trading_signal"   : (
            "📈 BULLISH — Tin tức tích cực, có thể cân nhắc mua" if overall == "BULLISH" else
            "📉 BEARISH — Tin tức tiêu cực, cân nhắc giảm vị thế" if overall == "BEARISH" else
            "➡️  NEUTRAL — Tin tức trung lập, theo dõi thêm"
        ),
    }


if __name__ == "__main__":
    test_headlines = [
        "Apple reports record quarterly earnings, beating analyst expectations",
        "Federal Reserve raises interest rates amid inflation concerns",
        "Tech stocks plunge as recession fears grow",
        "Goldman Sachs upgrades Vietnam market to overweight",
        "Bank faces massive losses due to bad loan portfolio",
    ]
    print("🔍 Testing FinBERT Sentiment Analysis...\n")
    result = predict(test_headlines)
    print(f"Overall: {result['overall_sentiment']}")
    print(f"Signal : {result['trading_signal']}")
    print(f"Summary: {result['summary']}\n")
    for d in result["details"]:
        print(f"  [{d['sentiment']:8s}] {d['confidence']:.2f} | {d['text'][:60]}")