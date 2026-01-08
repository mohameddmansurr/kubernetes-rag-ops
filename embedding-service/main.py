import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, VectorParams, Distance

app = FastAPI()

# 1. Load AI Model
print("Loading AI Model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Connect to Qdrant Database
# "host='qdrant'" works because Kubernetes DNS resolves the Service name 'qdrant' to the correct IP.
client = QdrantClient(host="qdrant", port=6333)
COLLECTION_NAME = "documents"

# 3. Safe Collection Creation
try:
    client.get_collection(COLLECTION_NAME)
    print(f"Collection '{COLLECTION_NAME}' already exists. Skipping creation.")
except Exception:
    # If get_collection fails, it means it likely doesn't exist, so we create it.
    try:
        print(f"Creating collection '{COLLECTION_NAME}'...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
    except Exception as e:
        # If creation fails (race condition or existing), we ignore it to prevent crashing
        print(f"Note: Collection creation skipped (might already exist). Error: {e}")

class Document(BaseModel):
    text: str

@app.post("/embed")
async def generate_embedding(doc: Document):
    if not doc.text:
        raise HTTPException(status_code=400, detail="No text provided")

    # A. Convert text to vector
    embeddings = model.encode(doc.text).tolist()

    # B. Save to Qdrant
    doc_id = str(uuid.uuid4()) # Generate a random ID
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=doc_id,
                vector=embeddings,
                payload={"original_text": doc.text} # We save the text too!
            )
        ]
    )

    return {
        "status": "stored",
        "id": doc_id,
        "vector_preview": embeddings[:5] # Just show first 5 numbers
    }

@app.post("/search")
async def search_documents(doc: Document):
    # 1. Convert the query text into a vector
    query_vector = model.encode(doc.text).tolist()

    # 2. Search Qdrant for the closest vectors
    search_result = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=3  # Return the top 3 matches
    )

    # 3. Format the results
    results = []
    for hit in search_result:
        results.append({
            "score": hit.score, # Confidence score (0 to 1)
            "text": hit.payload['original_text']
        })
    
    return {"results": results}
