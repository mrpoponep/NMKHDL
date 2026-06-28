from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

from langchain_google_genai import ChatGoogleGenerativeAI
from tools import create_retrieval_tools
from search_class import MilvusRetriever

# ===========================================================
# Initialize LLM + Agent
# ===========================================================

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=1.0,
)

retriever = MilvusRetriever(collection_name="hust_docs_v2")
document_tool = create_retrieval_tools(retriever)

system_prompt = """
Bạn là trợ lý tra cứu tài liệu chuyên nghiệp.

Nhiệm vụ:
- Phân tích câu hỏi.
- Sử dụng document_search_tool khi cần.
- Nếu người dùng nhắc đến năm thì truyền year vào tool.
- Sau khi nhận kết quả, tổng hợp ngắn gọn và trích dẫn nguồn.
"""

agent = create_agent(
    model=model,
    tools=[document_tool],
    system_prompt=system_prompt,
)

# ===========================================================
# FastAPI
# ===========================================================

app = FastAPI(title="Multi-turn Agent Demo")

# Lưu history theo session
conversation_store: Dict[str, List] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):

    history = conversation_store.get(req.session_id, [])

    history.append(HumanMessage(content=req.message))

    response = agent.invoke(
        {
            "messages": history
        }
    )

    # lưu lại toàn bộ conversation
    conversation_store[req.session_id] = response["messages"]

    answer = response["messages"][-1].content

    return ChatResponse(answer=answer)


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):

    conversation_store.pop(session_id, None)

    return {
        "message": "Conversation cleared."
    }


@app.get("/chat/{session_id}")
def get_history(session_id: str):

    history = conversation_store.get(session_id, [])

    return {
        "messages": [
            {
                "type": m.type,
                "content": getattr(m, "content", "")
            }
            for m in history
        ]
    }