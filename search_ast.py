from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Initialize the exact same local client and model
qdrant_client = QdrantClient(url="http://localhost:6333")
encoder = SentenceTransformer('all-MiniLM-L6-v2')

COLLECTION_NAME = "codebase_context_local"

def search_codebase(query_text: str, limit: int = 3):
    print(f"\n🔍 Searching codebase for: '{query_text}'...")
    
    # 1. Convert the natural language query into the same vector space
    query_vector = encoder.encode(query_text).tolist()
    
    # 2. Query Qdrant for the closest mathematical matches
    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit
    )
    
    # 3. Print out what the AI found
    for i, hit in enumerate(response.points, 1):
        payload = hit.payload
        print(f"\n--- MATCH #{i} (Score: {hit.score:.4f}) ---")
        print(f"File:   {payload.get('file_path')}")
        print(f"Type:   {payload.get('type').upper()}")
        print(f"Entity: {payload.get('name')}")
        if payload.get('parent_path'):
            print(f"Parent: {payload.get('parent_path')}")
        print(f"Signature: {payload.get('signature')}")
        print("\n[Source Code Segment]:")
        print(payload.get('source_code'))
        print("-" * 40)

if __name__ == "__main__":
    # Test a generic architectural concept. 
    # Change this query to match a feature inside the repo you cloned!
    # (e.g., "how do we initialize the client?", "handle connection timeout", "parse token")
    sample_query = "connection error handling" 
    
    search_codebase(sample_query, limit=2)