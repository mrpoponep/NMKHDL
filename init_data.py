from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from FlagEmbedding import BGEM3FlagModel
from tqdm import tqdm
import json

# ================= CONNECT =================
connections.connect(host="127.0.0.1", port="19530")
COLLECTION_NAME = "hust_docs_v2" # Đổi tên collection nếu cần

# Khởi tạo model BGE-M3
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

# ================= CREATE COLLECTION =================
def create_collection():
    if utility.has_collection(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' đã tồn tại. Đang xóa collection cũ...")
        utility.drop_collection(COLLECTION_NAME)
    
    # Định nghĩa Schema mới phù hợp với cấu trúc JSON
    fields = [
        # ID dạng chuỗi nên dùng VARCHAR, tắt auto_id vì data đã có sẵn ID
        FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=128, is_primary=True, auto_id=False),
        
        # Lưu trữ nội dung text và markdown
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        
        # Số lượng token
        FieldSchema(name="token_count", dtype=DataType.INT64),
        
        # Dùng kiểu JSON để lưu toàn bộ object metadata phức tạp (source_file, year, heading_path...)
        FieldSchema(name="metadata", dtype=DataType.JSON),
        
        # Vector nhúng (BGE-M3 có dim=1024)
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1024)
    ]

    schema = CollectionSchema(fields, description="HUST documents with detailed metadata")
    collection = Collection(name=COLLECTION_NAME, schema=schema)

    print(f"Đã tạo collection: {COLLECTION_NAME}")
    return collection

# ================= INSERT FUNCTION =================
def insert_documents(collection, data_list):
    ids = []
    texts = []
    token_counts = []
    metadatas = []
    embeddings = []

    print("Đang xử lý và tạo embedding...")
    for item in tqdm(data_list):
        print(item)
        doc_id = item["id"]
        text_content = item["text"]
        token_count = item.get("token_count", 0)
        metadata = item.get("metadata", {})
        
        # Embed trường text
        emb = model.encode(text_content)['dense_vecs'].tolist()
        
        ids.append(doc_id)
        texts.append(text_content)
        token_counts.append(token_count)
        metadatas.append(metadata)
        embeddings.append(emb)

    # Đóng gói data theo đúng thứ tự của fields trong Schema
    data = [
        ids,
        texts,
        token_counts,
        metadatas,
        embeddings
    ]

    collection.insert(data)
    print(f"Đã insert thành công {len(data_list)} documents.")

# ================= INDEX =================
def create_index(collection):
    print("Đang tạo index...")
    index_params = {
        "metric_type": "IP",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128}
    }

    collection.create_index(field_name="embedding", index_params=index_params)
    print("Đã tạo index xong.")

# ================= LOAD =================
def load_collection(collection):
    collection.load()
    print("Collection đã được load lên memory, sẵn sàng để search.")


# ================= MAIN =================
if __name__ == "__main__":
    # 1. Tạo Collection
    collection = create_collection()

    # 2. Đọc file JSON data (Cập nhật đường dẫn file nếu cần)
    data_path = r"C:\code\NMKHDL\chunks.json"
    with open(data_path, "r", encoding="utf8") as f:
        data = json.load(f)

    # 3. Insert dữ liệu
    insert_documents(collection, data)

    # 4. Tạo Index (chỉ cần gọi 1 lần sau khi insert hoặc trước khi load)
    create_index(collection)

    # 5. Load Collection
    load_collection(collection)