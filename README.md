# Financial Risk Intelligence Agent

End-to-end AI system combining Machine Learning and LangGraph ReAct Agent for real-time financial risk analysis in Fintech.

## Overview

This project builds a production-ready AI Agent that accepts natural language questions, automatically selects the appropriate ML model or tool, and returns detailed financial risk analysis with explainability.

**Ask in natural language → Agent calls the right tool → Get structured risk report**

## Model Performance

| Model | Dataset | Key Metric | Score |
|---|---|---|---|
| Credit Scoring | 150,000 records | ROC-AUC | 0.87 |
| Fraud Detection | 284,807 records (578:1 imbalance) | Avg Precision | 0.89 |
| Sentiment Analysis | FinBERT fine-tuned | Confidence | High |

## Architecture

```
User Question (natural language)
        |
  Streamlit UI  <->  FastAPI Backend
                          |
               LangGraph ReAct Agent (Gemini LLM)
               /          |          \
    credit_scoring  fraud_detection  news_sentiment
    XGBoost+SHAP    XGBoost+Optuna   FinBERT+NewsAPI
               \          |          /
            financial_risk_summary_tool
                          |
                  PDF Report Generator
```

## Features

- Credit scoring with XGBoost trained on Give Me Some Credit dataset (150K records), optimized via Optuna hyperparameter tuning, with SHAP explainability for each prediction
- Fraud detection on highly imbalanced credit card transaction data (578:1 ratio), achieving Avg Precision 0.89 with optimal threshold tuning
- Real-time financial news sentiment analysis using FinBERT, integrated with NewsAPI for live market signal generation
- LangGraph ReAct Agent orchestrating 6 tools: credit scoring, fraud detection, market data, news sentiment, risk summary, and PDF report generation
- FastAPI backend with REST endpoints and streaming support
- Streamlit UI with chat interface, risk score visualization, and one-click PDF report download
- Langfuse integration for LLM call tracing, cost tracking, and latency monitoring
- Docker Compose deployment for containerized production setup

## Tech Stack

| Layer | Technology |
|---|---|
| ML Models | XGBoost, Scikit-learn, Optuna, SHAP, FinBERT (HuggingFace) |
| LLM Agent | LangGraph, LangChain, Google Gemini |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Plotly |
| Monitoring | Langfuse |
| Data | yfinance, NewsAPI, Kaggle |
| Deployment | Docker, Docker Compose |

## Project Structure

```
financial-risk-agent/
├── src/
│   ├── models/
│   │   ├── credit_scorer.py        # XGBoost credit scoring model
│   │   ├── fraud_detector.py       # XGBoost fraud detection model
│   │   └── sentiment_analyzer.py  # FinBERT sentiment analysis
│   ├── agent/
│   │   ├── tools.py               # LangGraph tool definitions
│   │   └── graph.py               # ReAct agent graph
│   ├── api/
│   │   ├── main.py                # FastAPI application
│   │   └── schemas.py             # Pydantic request/response schemas
│   ├── reports/
│   │   ├── generator.py           # PDF report generator
│   │   └── templates/             # Jinja2 HTML templates
│   └── ui/
│       └── app.py                 # Streamlit dashboard
├── notebooks/
│   ├── model_experiments.ipynb    # Credit scoring experiments
│   └── fraud_experiments.ipynb    # Fraud detection experiments
├── data/
│   ├── processed/                 # Trained models and metadata
│   └── reports/                   # Generated PDF reports
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/your-username/financial-risk-agent.git
cd financial-risk-agent
```

### 2. Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```
GOOGLE_API_KEY=your_google_api_key
NEWS_API_KEY=your_newsapi_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 4. Download datasets and train models

```bash
kaggle competitions download -c GiveMeSomeCredit -p data/raw/
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/

python src/models/credit_scorer.py
python src/models/fraud_detector.py
```

### 5. Run the application

Terminal 1 - Start API server:

```bash
uvicorn src.api.main:app --reload --port 8000
```

Terminal 2 - Start UI:

```bash
streamlit run src/ui/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

### 6. Run with Docker

```bash
docker compose up --build
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Health check |
| POST | /analyze | Submit question to AI agent |
| POST | /report | Generate and download PDF report |
| GET | /docs | Interactive API documentation |

## Example Usage

**Credit Risk Analysis**

```
Input: "Analyze credit risk: customer aged 35, monthly income $3,000,
        debt ratio 0.5, 80% credit utilization, 1 late payment, 1 loan, 0 property"

Output: Default Probability: 77.2% | Risk Level: HIGH | Recommendation: REJECT
        Top Risk Factors: credit utilization (0.82), late payments (0.61), debt ratio (0.34)
```

**Fraud Detection**

```
Input: Transaction with anomalous V14, V4, V12 PCA components, Amount $450, Hour 3AM

Output: Fraud Probability: 94.3% | Classification: FRAUD | Risk Level: HIGH
```

**Market Sentiment**

```
Input: "Get latest Apple news and analyze sentiment for investment decision"

Output: Overall: NEUTRAL | Positive: 1 | Negative: 1 | Neutral: 3 | Signal: HOLD
```

## Model Development

Full experiment notebooks are available in the `notebooks/` directory, covering:

- Baseline comparison across Logistic Regression, Random Forest, and XGBoost
- SMOTE and SMOTETomek resampling experiments (result: no improvement over scale_pos_weight)
- Optuna hyperparameter tuning with 50 trials per model
- Threshold optimization using Precision-Recall curve analysis
- SHAP feature importance and explainability analysis

**Key finding:** SMOTE did not improve performance on either dataset. XGBoost with scale_pos_weight and Optuna-tuned hyperparameters consistently outperformed all alternatives.

## Monitoring

All LLM calls are traced via Langfuse, capturing:

- Token usage and cost per request
- End-to-end latency and tool call breakdown
- Input/output logging for debugging
- Session-level aggregation for usage analytics

## License

MIT License