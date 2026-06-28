from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tools import create_retrieval_tools
from search_class import MilvusRetriever

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=1.0, 
)
retriever = MilvusRetriever(collection_name="hust_docs_v2")
document_tool = create_retrieval_tools(retriever)
tools = [document_tool] 

system_prompt = """Bạn là trợ lý tra cứu tài liệu chuyên nghiệp.
Nhiệm vụ của bạn là phân tích câu hỏi của người dùng và sử dụng công cụ document_search_tool để tìm kiếm thông tin.
Quy tắc:
- Trích xuất từ khóa chính xác từ câu hỏi.
- Nếu người dùng nhắc đến năm cụ thể, HÃY điền tham số 'year' vào tool.
- Sau khi có kết quả từ tool, hãy tổng hợp lại một cách dễ hiểu, nhớ trích dẫn nguồn và năm của tài liệu.
"""

agent_executor = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt
)

chat_history = []

def run_query(user_input: str):
    global chat_history

    chat_history.append(HumanMessage(content=user_input))

    response = agent_executor.invoke(
        {"messages": chat_history}
    )

    chat_history = response["messages"]

    print(response["messages"][-1].content)

if __name__ == "__main__":
    run_query("Tìm cho tôi báo cáo về điểm cấp nước vùng nuôi tôm năm 2019")
    run_query("Có báo cáo nào năm 2020 không?")
    run_query("Cho tôi xem báo cáo mới nhất.")