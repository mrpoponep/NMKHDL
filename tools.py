from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Optional

def create_retrieval_tools(retriever):

    # ==========================================
    # 1. ĐỊNH NGHĨA INPUT SCHEMA BẰNG PYDANTIC
    # ==========================================
    class DocumentSearchInput(BaseModel):
        query: str = Field(
            description="Câu hỏi chính hoặc từ khóa cần tìm kiếm về tài liệu, báo cáo (bắt buộc)."
        )
        year: Optional[int] = Field(
            default=None, 
            description="Lọc tài liệu theo năm cụ thể. Ví dụ: 2019."
        )
        source_type: Optional[str] = Field(
            default=None, 
            description="Lọc theo định dạng file nguồn. Ví dụ: 'word_docx', 'pdf'."
        )

    # ==========================================
    # 2. KHỞI TẠO TOOL VỚI ARGS_SCHEMA
    # ==========================================
    @tool(args_schema=DocumentSearchInput)
    def document_search_tool(query: str, year: Optional[int] = None, source_type: Optional[str] = None) -> str:
        """
        Sử dụng tool này để tìm kiếm các báo cáo, tài liệu, và văn bản.
        Tuyệt đối sử dụng tool này khi người dùng hỏi về tài liệu chuyên môn, báo cáo năm.
        """
        try:
            # 1. Khởi tạo danh sách chứa các điều kiện filter
            expr_parts = []
            
            # 2. Xây dựng biểu thức filter an toàn cho Milvus
            if year is not None:
                expr_parts.append(f'metadata["year"] == {year}')
            
            if source_type:
                expr_parts.append(f'metadata["source_type"] == "{source_type}"')
            
            # Kết hợp các điều kiện bằng toán tử 'and'
            filter_expr = " and ".join(expr_parts) if expr_parts else None

            print("\n=== DOCUMENT RETRIEVER AGENT ===")
            print(f"Query  : {query}")
            print(f"Filter : {filter_expr}")

            # 3. Gọi hàm search từ class MilvusRetriever
            results = retriever.search(query=query, top_k=3, filter_expr=filter_expr)

            # 4. Kiểm tra và format kết quả trả về cho LLM
            if not results:
                print("Status : No documents found.")
                print("================================\n")
                return "Không tìm thấy tài liệu nào phù hợp với yêu cầu. Hãy thử thay đổi từ khóa hoặc bộ lọc."

            formatted_docs = []
            for i, res in enumerate(results, 1):
                metadata = res.get("metadata", {})
                
                doc_info = (
                    f"[Tài liệu {i}]\n"
                    f"- Nguồn: {metadata.get('source_name', 'Không xác định')}\n"
                    f"- Năm: {metadata.get('year', 'Không xác định')}\n"
                    f"- Nội dung:\n{res.get('text', '')}\n"
                )
                formatted_docs.append(doc_info)

            final_output = "\n".join(formatted_docs)
            
            print(f"Status : Retrieved {len(results)} documents.")
            print("================================\n")
            
            return final_output

        except Exception as e:
            return f"STATUS: ERROR\nMESSAGE: Document search tool failed\nDETAIL: {str(e)}"

    # Trả về tool đã được cấu hình đầy đủ
    return document_search_tool