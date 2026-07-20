import ast
import os
import uuid
from typing import List
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Initialize client and local model (Runs free on your local CPU/GPU)
qdrant_client = QdrantClient(url="http://localhost:6333")
encoder = SentenceTransformer('all-MiniLM-L6-v2') 

COLLECTION_NAME = "codebase_context_local"
VECTOR_SIZE = 384  # MiniLM outputs 384 dimensions

class CodeNode(BaseModel):
    id: str
    file_path: str
    name: str
    type: str  # "class", "function", or "method"
    parent: str = None
    signature: str
    docstring: str
    source_code: str

class ASTCodeExtractor(ast.NodeVisitor):
    """Walks the AST tree to pull out structured class and function information."""
    def __init__(self, file_path: str, file_content: str):
        self.file_path = file_path
        self.lines = file_content.splitlines()
        self.current_class = None
        self.nodes: List[CodeNode] = []

    def _get_source_segment(self, node: ast.AST) -> str:
        start_line = node.lineno - 1
        end_line = node.end_lineno
        return "\n".join(self.lines[start_line:end_line])

    def visit_ClassDef(self, node: ast.ClassDef):
        docstring = ast.get_docstring(node) or ""
        bases = [ast.unparse(b) for b in node.bases]
        signature = f"class {node.name}({', '.join(bases)}):"
        
        code_node = CodeNode(
            id=str(uuid.uuid4()),
            file_path=self.file_path,
            name=node.name,
            type="class",
            signature=signature,
            docstring=docstring,
            source_code=self._get_source_segment(node)
        )
        self.nodes.append(code_node)
        
        previous_class = self.current_class
        self.current_class = node.name
        self.generic_visit(node)
        self.current_class = previous_class

    def visit_FunctionDef(self, node: ast.FunctionDef):
        docstring = ast.get_docstring(node) or ""
        args = ast.unparse(node.args)
        node_type = "method" if self.current_class else "function"
        signature = f"def {node.name}({args}):"
        
        code_node = CodeNode(
            id=str(uuid.uuid4()),
            file_path=self.file_path,
            name=node.name,
            type=node_type,
            parent=self.current_class,
            signature=signature,
            docstring=docstring,
            source_code=self._get_source_segment(node)
        )
        self.nodes.append(code_node)

def parse_repository(root_dir: str) -> List[CodeNode]:
    all_nodes = []
    for root, dirs, files in os.walk(root_dir):
        # --- STAFF-GRADE FIX: Skip hidden directories like .git ---
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file in files:
            if file.endswith('.py'):
                full_path = os.path.join(root, file)
                try:
                    with open(full_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    tree = ast.parse(content, filename=full_path)
                    extractor = ASTCodeExtractor(full_path, content)
                    extractor.visit(tree)
                    all_nodes.extend(extractor.nodes)
                except Exception as e:
                    print(f"Skipping {full_path} due to parsing error: {e}")
    return all_nodes

def init_qdrant_collection():
    """Ensure our vector collection exists with the correct vector dimensions."""
    collections = qdrant_client.get_collections().collections
    exists = any(c.name == COLLECTION_NAME for c in collections)
    
    if not exists:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"Collection '{COLLECTION_NAME}' created.")

def index_nodes(nodes: List[CodeNode]):
    """Generates embeddings locally and upserts structural contexts to Qdrant."""
    if not nodes:
        print("No code entities found to index.")
        return

    print(f"Generating local embeddings for {len(nodes)} code entities...")
    
    for node in nodes:
        # Construct the context block to represent the node semantically
        embedding_text = f"File: {node.file_path}\nType: {node.type}\nSignature: {node.signature}\nDocstring: {node.docstring}\n"
        
        # Generate the vector locally via sentence-transformers
        vector = encoder.encode(embedding_text).tolist()

        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=node.id,
                    vector=vector,
                    payload=node.model_dump()
                )
            ]
        )
    print("Ingestion complete successfully!")

if __name__ == "__main__":
    init_qdrant_collection()
    
    TARGET_REPO = "./src" 
    if not os.path.exists(TARGET_REPO):
        os.makedirs(TARGET_REPO, exist_ok=True)
        with open(f"{TARGET_REPO}/example.py", "w") as f:
            f.write("class DatabaseConnector:\n    '''Manages connections to backend cluster.'''\n    def connect(self, timeout: int = 30):\n        return True\n")

    nodes = parse_repository(TARGET_REPO)
    index_nodes(nodes)