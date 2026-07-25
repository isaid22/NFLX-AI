# Repository Documentation

## 🛠️ Execution & Deployment Guide
### 1. Environment Setup
Activate your localized virtual environment and install dependencies:
```bash
source /home/xps15/ai_venv/bin/activate
pip install langgraph qdrant-client sentence-transformers ollama pytest typing_extensions



# Start Qdrant container
docker-compose up -d

# Index the target codebase context
python ingest_ast.py

# 1. Ensure the internal tracking directory exists. In current directory:
mkdir -p src/

# 2. Clone the enterprise source code repository into the expected target folder
git clone https://github.com/NVIDIA/TensorRT-LLM.git src/TensorRT-LLM
```
You may clone other repo as well. This particular repo is used as an example.

## Infrastructure Initialization and Docker Setup

Fetch the vector database runtime environment and populate it with structural code contexts:

```bash
# 1. Pull the official Qdrant Docker image
docker pull qdrant/qdrant:latest

# 2. Spin up the Qdrant container background process
docker-compose up -d

# 3. Index the target codebase context
python ingest_ast.py
```

This should pull the Qdrant docker image to your environment.

## Run the Production Pipeline

Execute the multi-agent graph to trigger the automatic generation, parsing, and runtime testing loop:

```bash
python agent_graph.py
```

This executes the multi-agents pipeline for automatic curation of code submission and error correction.

## 1. Engineering Milestones
- **Milestone 1: Requirement Analysis & Design**: Initial specification of data flow and reactive state bindings.
- **Milestone 2: Core Engine Integration**: Implementation of visualization engines (Canvas, D3, Plot).
- **Milestone 3: Reactive State Implementation**: Finalization of the state proxy and subscriber pattern.
- **Milestone 4: Performance Tuning**: Optimization of 60fps render loops and layout reflows.
- **Milestone 5: Final Validation & Deployment**: Integration testing and shell compatibility verification.

## 2. Localized Layout Architecture
The system utilizes a decoupled layout engine that handles bidirectional text (RTL/LTR) and responsive container scaling. Standard units are processed via coordinate mapping to ensure consistency across variable viewport dimensions.

## 3. Virtual Environment Configuration
- **Runtime**: sandboxed-iframe
- **Isolation**: Memory-isolated contexts for Host and Sandbox.
- **State Sync**: Serialized reactive proxy updates via postMessage.
- **Dependencies**: Bundled internal libraries only.

## 4. Vector Database Visualization
- copy and paste [JSON file](qdrant-example.json) into the code panel of Qdrant dashboard visualization tab.