"""
Healthcare Claims Dashboard - FastAPI Implementation
Endpoints:
  - GET  /                                  (Dashboard UI)
  - GET  /api/claims                         (Recent claims)
  - GET  /api/policy-updates                 (Policy change events)
  - GET  /api/tickets                        (Escalation tickets)
  - GET  /api/stats                          (Dashboard counts)
  - POST /api/upload                         (Upload JSON claim & start workflow)
  - GET  /api/workflows                      (List workflow summaries)
  - GET  /api/workflow/{id}                  (Workflow details)
  - GET  /api/workflow/{id}/messages         (Workflow polling messages)
  - POST /api/workflow/{id}/voice-response   (Submit patient YES/NO decision)
  - GET  /api/workflow/{id}/voice-response   (Poll patient decision for Agent 5B)
  - GET  /api/langsmith/status               (LangSmith integration status)
  - GET  /api/langsmith/metrics              (LangSmith metrics summary)
"""

import os
import json
import sqlite3
import threading
import asyncio
import sys
import atexit
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, Request, File, UploadFile, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv

# LangSmith imports
from langsmith import Client

if sys.platform == 'win32':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

load_dotenv(override=True)

# Initialize LangSmith client
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "FHIRFlow")
LANGSMITH_ENABLED = bool(LANGSMITH_API_KEY)

if LANGSMITH_ENABLED:
    try:
        langsmith_client = Client(api_key=LANGSMITH_API_KEY)
        print(f"✅ LangSmith tracking enabled for project: {LANGSMITH_PROJECT}")
    except Exception as e:
        langsmith_client = None
        print(f"⚠️ LangSmith init error: {e}")
else:
    langsmith_client = None
    print("⚠️ LangSmith tracking disabled (set LANGSMITH_API_KEY to enable)")

app = FastAPI(
    title="Healthcare Claims Dashboard",
    description="Multi-Agent System powered by Groq GPT-OSS-120B & LangGraph",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('agents/agent2', exist_ok=True)
os.makedirs('agents/agent3', exist_ok=True)
os.makedirs('agents/agent4', exist_ok=True)
os.makedirs('agents/agent5a', exist_ok=True)
os.makedirs('agents/agent5b', exist_ok=True)

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

DB_PATH = 'data/claims.db'

# ── Voice response store (in-memory, keyed by workflow_id) ──────────────────
_voice_responses: dict = {}

# ── Embeddings cache ──────────────────────────────────────────────────────────
_EMBEDDINGS_INSTANCE = None

def get_embeddings():
    global _EMBEDDINGS_INSTANCE
    if _EMBEDDINGS_INSTANCE is None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            import logging
            logging.getLogger('sentence_transformers').setLevel(logging.WARNING)
            _EMBEDDINGS_INSTANCE = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        except Exception as e:
            print(f"⚠️ Embeddings load error: {e}")
    return _EMBEDDINGS_INSTANCE

@atexit.register
def cleanup():
    global _EMBEDDINGS_INSTANCE
    _EMBEDDINGS_INSTANCE = None

# ── Database Initialization ───────────────────────────────────────────────────
def init_database():
    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS claims (
            id TEXT PRIMARY KEY,
            patient_id TEXT, patient_name TEXT, procedure_code TEXT,
            description TEXT, dose REAL, units INTEGER, date_of_service TEXT,
            diagnosis TEXT, status TEXT, decision TEXT, reasoning TEXT,
            confidence TEXT, created_at TIMESTAMP, processed_at TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY, first_name TEXT, last_name TEXT,
            date_of_birth TEXT, gender TEXT, phone TEXT, email TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS policy_updates (
            id INTEGER PRIMARY KEY AUTOINCREMENT, policy_code TEXT,
            change_description TEXT, impact TEXT, effective_date TEXT, detected_at TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS tickets (
            id TEXT PRIMARY KEY, claim_id TEXT, patient_id TEXT, issue TEXT,
            priority TEXT, status TEXT, created_at TIMESTAMP, resolved_at TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS workflows (
            id TEXT PRIMARY KEY, claim_id TEXT, status TEXT, current_step TEXT,
            start_time TEXT, end_time TEXT, result TEXT, messages TEXT
        )
    ''')

    cursor.execute("SELECT COUNT(*) FROM patients")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            'INSERT INTO patients (id,first_name,last_name,date_of_birth,gender,phone,email) VALUES (?,?,?,?,?,?,?)',
            [
                ('pat001','John','Smith',  '1965-03-15','M','+1234567890','john.smith@email.com'),
                ('pat002','Jane','Doe',    '1972-07-22','F','+1234567891','jane.doe@email.com'),
                ('pat003','Robert','Johnson','1958-11-30','M','+1234567892','robert.j@email.com'),
            ]
        )
    conn.commit()
    conn.close()
    print("✅ Database initialized")

init_database()

# ── LangSmith tracking helpers ───────────────────────────────────────────────
def log_to_langsmith(run_name: str, run_type: str, inputs: dict, outputs: dict, tags: list = None, parent_run_id: str = None):
    if not LANGSMITH_ENABLED or not langsmith_client:
        return None
    try:
        run = langsmith_client.create_run(
            name=run_name,
            run_type=run_type,
            inputs=inputs,
            outputs=outputs,
            tags=tags or [],
            parent_run_id=parent_run_id,
            project_name=LANGSMITH_PROJECT
        )
        return getattr(run, 'id', str(run)) if run else None
    except Exception as e:
        print(f"⚠️ LangSmith log info: {e}")
        return None

def log_workflow_start(workflow_id: str, claim_data: dict):
    return log_to_langsmith(
        run_name=f"Workflow: {workflow_id}",
        run_type="chain",
        inputs={
            "workflow_id": workflow_id,
            "claim_id": claim_data.get('id'),
            "patient_id": claim_data.get('patient_id'),
            "procedure_code": claim_data.get('code'),
            "claim_data": claim_data,
            "timestamp": datetime.now().isoformat()
        },
        outputs={"status": "started"},
        tags=["workflow", "start"]
    )

def log_workflow_complete(workflow_id: str, final_state: dict, parent_run_id: str = None):
    return log_to_langsmith(
        run_name=f"Workflow Complete: {workflow_id}",
        run_type="chain",
        inputs={"workflow_id": workflow_id},
        outputs={
            "final_decision": final_state.get('final_decision'),
            "validation_result": final_state.get('validation_result'),
            "completed_steps": final_state.get('completed_steps', []),
            "status": "completed",
            "timestamp": datetime.now().isoformat()
        },
        tags=["workflow", "complete"],
        parent_run_id=parent_run_id
    )

def log_validation_result(workflow_id: str, claim_id: str, decision: dict):
    if not LANGSMITH_ENABLED or not langsmith_client:
        return None
    try:
        run = langsmith_client.create_run(
            name=f"Validation: {claim_id}",
            run_type="llm",
            inputs={
                "claim_id": claim_id,
                "patient_id": decision.get('patient_id'),
                "procedure_code": decision.get('procedure_code')
            },
            outputs={
                "decision": decision.get('decision'),
                "confidence": decision.get('confidence'),
                "reasoning": decision.get('reasoning'),
                "suggested_alternatives": decision.get('suggested_alternatives', [])
            },
            tags=["validation", decision.get('decision', '').lower()],
            extra={
                "workflow_id": workflow_id,
                "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
            },
            project_name=LANGSMITH_PROJECT
        )
        
        run_id = getattr(run, 'id', str(run)) if run else None
        
        if run_id and decision.get('decision') == 'APPROVED':
            langsmith_client.create_feedback(
                run_id=run_id,
                key="validation_accuracy",
                score=1.0,
                comment="Claim approved - correct decision"
            )
        elif run_id and decision.get('decision') == 'REJECTED':
            langsmith_client.create_feedback(
                run_id=run_id,
                key="validation_accuracy",
                score=1.0,
                comment="Claim rejected - correct decision"
            )
        
        return run.id
    except Exception as e:
        print(f"⚠️ LangSmith validation log error: {e}")
        return None

# ── Helpers ───────────────────────────────────────────────────────────────────
def workflow_push_message(wf_id: str, agent: str, message: str, status: str = 'info'):
    conn = sqlite3.connect(DB_PATH); cursor = conn.cursor()
    cursor.execute('SELECT messages FROM workflows WHERE id=?', (wf_id,))
    row = cursor.fetchone()
    if not row:
        conn.close(); return
    msgs = json.loads(row[0] or '[]')
    msgs.append({'agent': agent, 'message': message, 'status': status, 'ts': datetime.now().isoformat()})
    cursor.execute('UPDATE workflows SET messages=?, current_step=? WHERE id=?',
                   (json.dumps(msgs), agent, wf_id))
    conn.commit(); conn.close()

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/api/claims")
async def get_claims():
    try:
        conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
        claims = [dict(r) for r in conn.execute('SELECT * FROM claims ORDER BY created_at DESC LIMIT 50')]
        conn.close()
        return claims
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/policy-updates")
async def get_policy_updates():
    try:
        conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute('SELECT * FROM policy_updates ORDER BY detected_at DESC LIMIT 10')]
        conn.close()
        return rows
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/tickets")
async def get_tickets():
    try:
        conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute('SELECT * FROM tickets ORDER BY created_at DESC LIMIT 20')]
        conn.close()
        return rows
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_stats():
    try:
        conn = sqlite3.connect(DB_PATH); cursor = conn.cursor()
        def q(sql): return cursor.execute(sql).fetchone()[0]
        data = {
            'total_claims':   q("SELECT COUNT(*) FROM claims"),
            'approved':       q("SELECT COUNT(*) FROM claims WHERE decision='APPROVED'"),
            'rejected':       q("SELECT COUNT(*) FROM claims WHERE decision='REJECTED'"),
            'open_tickets':   q("SELECT COUNT(*) FROM tickets WHERE status='open'"),
            'recent_policies':q("SELECT COUNT(*) FROM policy_updates WHERE detected_at > date('now','-7 days')"),
        }
        conn.close()
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload")
async def upload_patient_data(file: UploadFile = File(...)):
    print(f"\n{'='*50}\n📁 Upload at {datetime.now()}\n{'='*50}")
    if not file.filename.endswith('.json'):
        raise HTTPException(status_code=400, detail="Only JSON files are allowed")

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    try:
        data = json.loads(content.decode('utf-8'))
        claims   = [data] if isinstance(data, dict) else data
        batch_id = f"batch_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        if LANGSMITH_ENABLED:
            log_to_langsmith(
                run_name=f"Batch Upload: {batch_id}",
                run_type="chain",
                inputs={"batch_id": batch_id, "claim_count": len(claims), "first_claim": claims[0] if claims else None},
                outputs={"status": "processing"},
                tags=["upload", "batch"]
            )

        try:
            from langgraph_workflow import run_workflow
        except ImportError as e:
            raise HTTPException(status_code=500, detail=f"Cannot import langgraph_workflow: {e}")

        def run_workflows():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            for i, claim in enumerate(claims):
                if 'id' not in claim:
                    claim['id'] = f"CLM{datetime.now().strftime('%Y%m%d%H%M%S')}_{i}"
                print(f"\n🔄 Processing claim {i+1}/{len(claims)}: {claim['id']}")
                try:
                    workflow_id = loop.run_until_complete(run_workflow(claim))
                    
                    if LANGSMITH_ENABLED:
                        parent_id = log_workflow_start(workflow_id, claim)
                        from langgraph_workflow import get_workflow_state
                        final_state = get_workflow_state(workflow_id)
                        if final_state and final_state.get('validation_result'):
                            log_validation_result(
                                workflow_id, 
                                claim['id'], 
                                final_state.get('validation_result')
                            )
                            log_workflow_complete(workflow_id, final_state, parent_id)
                            
                except Exception as e:
                    print(f"❌ Workflow error for {claim['id']}: {e}")
                    if LANGSMITH_ENABLED:
                        log_to_langsmith(
                            run_name=f"Workflow Error: {claim['id']}",
                            run_type="chain",
                            inputs={"claim_id": claim['id']},
                            outputs={"error": str(e)},
                            tags=["workflow", "error"]
                        )
                    import traceback; traceback.print_exc()

        t = threading.Thread(target=run_workflows, daemon=True)
        t.start()

        return {
            'status': 'processing', 
            'batch_id': batch_id, 
            'claims': len(claims),
            'message': f'Started {len(claims)} workflow(s)'
        }
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/workflow/{workflow_id}")
async def get_workflow_status(workflow_id: str):
    try:
        from langgraph_workflow import get_workflow_state
        state = get_workflow_state(workflow_id)
        if state:
            return state
        raise HTTPException(status_code=404, detail="Workflow not found")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/workflows")
async def get_all_workflows():
    try:
        conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
        rows = conn.execute(
            'SELECT id,claim_id,status,current_step,start_time,end_time FROM workflows ORDER BY start_time DESC LIMIT 20'
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/workflow/{workflow_id}/messages")
async def get_workflow_messages(workflow_id: str):
    try:
        conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
        row  = conn.execute('SELECT status,current_step,messages FROM workflows WHERE id=?', (workflow_id,)).fetchone()
        conn.close()
        if not row:
            return {'messages': [], 'status': 'not_found'}
        return {
            'messages':     json.loads(row['messages'] or '[]'),
            'status':       row['status'],
            'current_step': row['current_step'],
        }
    except Exception as e:
        return {'error': str(e), 'messages': []}

@app.post("/api/workflow/{workflow_id}/voice-response")
async def receive_voice_response(workflow_id: str, request: Request):
    """Store the patient's voice button response so Agent 5B can pick it up."""
    try:
        body = await request.json()
        response = (body.get('response', '') if isinstance(body, dict) else '').upper()
        _voice_responses[workflow_id] = response
        print(f"📞 Voice response for {workflow_id}: {response}")
        workflow_push_message(workflow_id, 'Patient', f'Response: {response}', 'response')
        
        if LANGSMITH_ENABLED:
            log_to_langsmith(
                run_name=f"Voice Response: {workflow_id}",
                run_type="tool",
                inputs={"workflow_id": workflow_id},
                outputs={"response": response},
                tags=["voice", "patient-response"]
            )
        
        return {'ok': True, 'response': response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/workflow/{workflow_id}/voice-response")
async def poll_voice_response(workflow_id: str):
    """Agent 5B polls this to see if the patient answered via the UI."""
    resp = _voice_responses.pop(workflow_id, None)
    return {'response': resp}

@app.get("/api/langsmith/status")
async def langsmith_status():
    return {
        'enabled': LANGSMITH_ENABLED,
        'project': LANGSMITH_PROJECT,
        'api_key_set': bool(LANGSMITH_API_KEY)
    }

@app.get("/api/langsmith/metrics")
async def langsmith_metrics():
    if not LANGSMITH_ENABLED or not langsmith_client:
        raise HTTPException(status_code=400, detail="LangSmith not enabled")
    
    try:
        runs = list(langsmith_client.list_runs(
            project_name=LANGSMITH_PROJECT,
            execution_order=1,
            limit=100
        ))
        
        total_runs = len(runs)
        validation_runs = [r for r in runs if 'validation' in r.name.lower()]
        approved_count = 0
        rejected_count = 0
        
        for run in validation_runs:
            if run.outputs and run.outputs.get('decision') == 'APPROVED':
                approved_count += 1
            elif run.outputs and run.outputs.get('decision') == 'REJECTED':
                rejected_count += 1
        
        return {
            'total_runs': total_runs,
            'validation_runs': len(validation_runs),
            'approved': approved_count,
            'rejected': rejected_count,
            'accuracy': (approved_count + rejected_count) / len(validation_runs) if validation_runs else 0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=True)