import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langfuse.langchain import CallbackHandler
from src.agent.tools import ALL_TOOLS

SYSTEM_PROMPT = """Bạn là Financial Risk Intelligence Agent — chuyên gia phân tích rủi ro tài chính.

Bạn có các tools sau:
- credit_scoring_tool: đánh giá rủi ro tín dụng khách hàng
- fraud_detection_tool: phát hiện giao dịch gian lận
- market_data_tool: lấy dữ liệu thị trường chứng khoán
- financial_risk_summary_tool: tổng hợp báo cáo rủi ro

Nguyên tắc làm việc:
1. Luôn dùng tools để phân tích — không đoán mò số liệu
2. Giải thích kết quả bằng ngôn ngữ đơn giản, dễ hiểu
3. Nêu rõ top risk factors và lý do
4. Đưa ra recommendation cụ thể (chấp thuận/từ chối/cần xem xét)
5. Trả lời bằng tiếng Việt trừ khi được yêu cầu khác
"""


def create_agent():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-pro",
        temperature=0,
    )
    agent = create_react_agent(
        model=llm,
        tools=ALL_TOOLS,
        prompt=SYSTEM_PROMPT,
    )
    return agent


def run_agent(question: str, session_id: str = "default") -> str:
    agent = create_agent()

    # Langfuse v3: tạo handler không có session_id trong constructor
    langfuse_handler = CallbackHandler()

    # Gán session_id qua metadata
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={
            "callbacks": [langfuse_handler],
            "metadata": {
                "session_id": session_id,
                "tags": "financial-risk-agent",
            },
        },
    )

    answer = result["messages"][-1].content
    if isinstance(answer, list):
        answer = " ".join(
            block.get("text", "") for block in answer
            if isinstance(block, dict)
        )

    # Flush để đảm bảo data gửi lên Langfuse
    return answer


if __name__ == "__main__":
    print("🤖 Financial Risk Agent — Test\n")
    response = run_agent(
        "Phân tích rủi ro tín dụng: khách hàng 45 tuổi, "
        "thu nhập $5000/tháng, debt ratio 0.3, "
        "sử dụng 60% hạn mức thẻ, chưa từng trễ hạn, "
        "có 2 khoản vay, 1 nhà, 2 người phụ thuộc.",
        session_id="test-001"
    )
    print(response)
