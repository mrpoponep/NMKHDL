from pymilvus import connections, Collection
from FlagEmbedding import BGEM3FlagModel
import os

class MilvusRetriever:
    def __init__(
        self,
        collection_name="hust_docs_v2",
        uri="https://in03-1add51e78766c58.serverless.aws-eu-central-1.cloud.zilliz.com",
        token=None,
    ):
        print("Đang kết nối tới Zilliz Cloud...")

        if token is None:
            token = os.getenv("MILVUS_TOKEN")

        connections.connect(
            alias="default",
            uri=uri,
            token=token,
        )

        self.collection = Collection(collection_name)
        self.collection.load()

        print("Đang load model BGE-M3...")
        self.model = BGEM3FlagModel(
            "BAAI/bge-m3",
            use_fp16=True
        )

        print("Sẵn sàng tìm kiếm!")

    def search(self, query: str, top_k: int = 5, filter_expr: str = None):
        """
        Nhận query text, chuyển thành vector và tìm kiếm trong Milvus.
        
        Args:
            query (str): Câu hỏi hoặc nội dung cần tìm.
            top_k (int): Số lượng kết quả muốn trả về.
            filter_expr (str): Biểu thức điều kiện (nếu muốn lọc theo metadata).
            
        Returns:
            list[dict]: Danh sách các kết quả tìm được.
        """
        query_vector = self.model.encode(query)['dense_vecs'].tolist()

        search_params = {
            "metric_type": "IP", 
            "params": {"nprobe": 16} 
        }

        results = self.collection.search(
            data=[query_vector],
            anns_field="embedding", 
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["text", "metadata", "token_count"] 
        )

        formatted_results = []
        hits = results[0] 
        
        for hit in hits:
            formatted_results.append({
                "id": hit.id,
                "score": hit.distance, 
                "text": hit.entity.get("text"),
                "token_count": hit.entity.get("token_count"),
                "metadata": hit.entity.get("metadata")
            })

        return formatted_results
    

if __name__ == "__main__":
    retriever = MilvusRetriever(collection_name="hust_docs_v2")

    query = "Báo cáo quan trắc môi trường vùng nuôi tôm"
    print(f"\nQuery: '{query}'")
    
    search_results = retriever.search(query=query, top_k=3)

    for idx, res in enumerate(search_results, 1):
        print("-" * 50)
        print(f"Kết quả {idx} | Độ tương đồng (Score): {res['score']:.4f}")
        print(f"ID: {res['id']}")
        print(f"Năm: {res['metadata'].get('year', 'N/A')}") 
        print(f"Nguồn: {res['metadata'].get('source_file', 'N/A')}")
        print(f"Trích đoạn Text: \n{res['text'][:200]}...") 