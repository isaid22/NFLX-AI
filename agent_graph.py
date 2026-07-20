import os
import re
import sys
import subprocess
import ollama
from typing import Annotated, List, Dict, Any, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# Import local context systems
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

print("Connecting to local context structures...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')
qdrant_client = QdrantClient("http://localhost:6333")
COLLECTION_NAME = "codebase_context_local" 

# Clean sandboxed pathing to isolate pytest from heavy package initializers
SANDBOX_DIR = "./sandbox_eval"
TARGET_FILE = os.path.join(SANDBOX_DIR, "ipc_modified_test.py")
TEST_FILE = os.path.join(SANDBOX_DIR, "test_ipc_generated.py")
os.makedirs(SANDBOX_DIR, exist_ok=True)

class CodebaseAgentState(TypedDict):
    task: str                          
    retrieved_context: List[Dict[str, Any]] 
    code_modifications: Dict[str, str] 
    verification_logs: str             
    iteration_count: int               
    active_system_prompt: str  

def search_agent_node(state: CodebaseAgentState) -> Dict[str, Any]:
    task_text = state["task"]
    query_vector = encoder.encode(task_text).tolist()
    response = qdrant_client.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=1)
    
    extracted_payloads = []
    for hit in response.points:
        extracted_payloads.append({
            "file_path": hit.payload.get("file_path"),
            "name": hit.payload.get("name"),
            "source_code": hit.payload.get("source_code")
        })
    return {"retrieved_context": extracted_payloads, "iteration_count": 0}

def writer_agent_node(state: CodebaseAgentState) -> Dict[str, Any]:
    current_iteration = state.get("iteration_count", 0) + 1
    context_str = ""
    for ctx in state["retrieved_context"]:
        context_str += f"\n--- File: {ctx['file_path']} ---\n{ctx['source_code']}\n"
        
    user_content = f"Task Goal: {state['task']}\n\nRelevant Code Context available:\n{context_str}\n"
    
    if "FAIL" in state.get("verification_logs", ""):
        user_content += f"\nCRITICAL PRODUCTION TESTING FAILURE:\nYour previous code layout failed dynamic unit tests. Analyze this execution traceback log and rewrite the logic to fix the behavior:\n{state['verification_logs']}\n"

    response = ollama.chat(
        model='deepseek-coder:6.7b',
        messages=[
            {'role': 'system', 'content': state["active_system_prompt"]},
            {'role': 'user', 'content': user_content}
        ],
        options={'temperature': 0.1, 'num_predict': 1024} 
    )
    
    raw_output = response['message']['content'].strip()
    
    cleaned_code = raw_output
    markdown_match = re.search(r"```(?:python)?(.*?)```", raw_output, re.DOTALL)
    
    if markdown_match:
        cleaned_code = markdown_match.group(1).strip()
    else:
        keyword_match = re.search(r"(def \w+\(.*?\):.*|import \w+.*)", raw_output, re.DOTALL)
        if keyword_match:
            cleaned_code = keyword_match.group(1).strip()

    return {
        "code_modifications": {TARGET_FILE: cleaned_code},
        "iteration_count": current_iteration
    }

def verification_agent_node(state: CodebaseAgentState) -> Dict[str, Any]:
    proposed_code = state["code_modifications"][TARGET_FILE]
    
    # 1. Write the isolated code module
    with open(TARGET_FILE, "w") as f:
        f.write(proposed_code)
        
    # 2. Write the isolated dynamic test spec
    test_code_spec = """
import pytest
from ipc_modified_test import notify_with_retry

class MockSocketSystem:
    def __init__(self, fail_count=5):
        self.fail_count = fail_count
        self.attempts = 0
        
    def connect_and_send(self, msg):
        self.attempts += 1
        if self.attempts <= self.fail_count:
            raise ConnectionError("Network transport layer handshake failed.")
        return "ACK"

def test_retry_mechanism_exhaustion():
    mock_sys = MockSocketSystem(fail_count=5)
    result = notify_with_retry(mock_sys, "test_payload")
    assert result is False, "Should return False when retries are entirely exhausted"
    assert mock_sys.attempts == 3, f"Expected exactly 3 retry loop boundaries, got {mock_sys.attempts}"

def test_retry_mechanism_recovery():
    mock_sys = MockSocketSystem(fail_count=2)
    result = notify_with_retry(mock_sys, "test_payload")
    assert result is True, "Should return True if it recovers within retry limits"
    assert mock_sys.attempts == 3, f"Expected exactly 3 total attempts for a 3rd-try recovery"
"""
    with open(TEST_FILE, "w") as f:
        f.write(test_code_spec.strip())
        
    # 3. Invoke pytest execution safely within the isolated sandbox path
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{SANDBOX_DIR}:{env.get('PYTHONPATH', '')}"
        
        result = subprocess.run(
            [sys.executable, "-m", "pytest", TEST_FILE, "-v"],
            capture_output=True,
            text=True,
            env=env,
            timeout=10
        )
        
        if result.returncode == 0:
            print("       ✅ Pytest Verification Suite Passed: Runtime behavior matches specifications perfectly.")
            logs = "SUCCESS"
        else:
            print("       ❌ Pytest Verification Suite Failed: Logic broke runtime assertions.")
            logs = f"FAIL:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            
    except Exception as e:
        logs = f"FAIL: Test runner execution crash: {str(e)}"
        
    return {"verification_logs": logs}

def route_after_verification(state: CodebaseAgentState) -> Literal["writer_agent", "__end__"]:
    if state["verification_logs"] == "SUCCESS":
        return END
    if state["iteration_count"] >= 2: 
        print("       ⚠️ Max verification threshold reached. Ending cycle.")
        return END
    print("       🔄 Routing back to Writer Agent with test error feedback loop...")
    return "writer_agent"

# Assemble Graph System
workflow = StateGraph(CodebaseAgentState)
workflow.add_node("search_agent", search_agent_node)
workflow.add_node("writer_agent", writer_agent_node)
workflow.add_node("verification_agent", verification_agent_node)
workflow.add_edge(START, "search_agent")
workflow.add_edge("search_agent", "writer_agent")
workflow.add_edge("writer_agent", "verification_agent")
workflow.add_conditional_edges("verification_agent", route_after_verification, {"writer_agent": "writer_agent", END: END})
app = workflow.compile()

if __name__ == "__main__":
    strict_prompt = (
        "Your output must be 100% executable Python code without any wrapping markdown blocks or explanations. "
        "Task Requirement: Write a clean function named `notify_with_retry(socket_system, message)` that tries to execute "
        "`socket_system.connect_and_send(message)` inside a loop up to 3 times. "
        "If a ConnectionError exception is raised, catch it and continue the loop. "
        "If the call succeeds, immediately return True. If it fails all 3 times, return False."
    )
    
    print("\n=======================================================")
    print("🚀 RUNNING LIVE MULTI-AGENT WORKFLOW WITH PYTEST GATING")
    print("=======================================================\n")
    
    final_state = app.invoke({
        "task": "Implement a network connection notify_with_retry function with a max 3 loop trial ceiling.",
        "retrieved_context": [],
        "code_modifications": {},
        "verification_logs": "",
        "iteration_count": 0,
        "active_system_prompt": strict_prompt
    })
    
    print("\n=======================================================")
    print(f"🏁 FINAL CONVERGENCE RESULT: {final_state['verification_logs']}")
    print("=======================================================\n")
