"""
All HTTP routes for MedAssist AI.
Imported and registered in main.py via app.include_router(router).
"""
import io
import json
from typing import Optional

import pypdf
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

from app.agents.workflow import run_workflow, run_workflow_stream
from app.core.config import settings
from app.db.database import AsyncSessionLocal, Patient, PatientDocument
from app.services.rag_service import rag_service
from app.tools.appointment_tools import (
    cancel_appointment,
    fetch_slots,
    modify_appointment,
    retrieve_appointments,
)
from sqlalchemy import select

router = APIRouter()


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role   : str
    content: str


class ChatRequest(BaseModel):
    message      : str
    history      : list[ChatMessage] = []
    patient_name : str = ""
    patient_phone: str = ""


class ChatResponse(BaseModel):
    response    : str
    intent      : str
    agent_path  : list[str]
    tool_calls  : list[dict]
    rag_context : list[dict]
    language    : str
    doc_insights: dict = {}


class FetchSlotsRequest(BaseModel):
    department: str
    date      : str


class BookAppointmentRequest(BaseModel):
    patient_name    : str
    phone           : str
    department      : str
    doctor_name     : str
    appointment_date: str
    time_slot       : str
    notes           : Optional[str] = ""


class CancelRequest(BaseModel):
    appointment_id: int
    reason        : Optional[str] = ""


class ModifyRequest(BaseModel):
    appointment_id: int
    new_date      : Optional[str] = None
    new_time_slot : Optional[str] = None
    new_doctor    : Optional[str] = None


# ─── Health ───────────────────────────────────────────────────────────────────

@router.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "app": settings.APP_NAME, "version": settings.APP_VERSION}


@router.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy", "rag_docs": rag_service.collection.count()}


# ─── AI Chat (non-streaming) ──────────────────────────────────────────────────

@router.post("/api/chat", response_model=ChatResponse, tags=["AI Chat"])
async def chat(request: ChatRequest):
    """
    Full multi-agent LangGraph workflow (non-streaming).
    Returns complete response + execution trace.
    """
    messages = [{"role": m.role, "content": m.content} for m in request.history]
    result   = await run_workflow(
        query         = request.message,
        messages      = messages,
        patient_name  = request.patient_name,
        patient_phone = request.patient_phone,
    )
    return ChatResponse(**result)


# ─── AI Chat (streaming SSE) ──────────────────────────────────────────────────

@router.post("/api/chat/stream", tags=["AI Chat"])
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint using Server-Sent Events.

    The client receives a stream of SSE frames:
      event: agent_start  — an agent node began
      event: tool_call    — tool invocation + result
      event: rag_context  — retrieved knowledge chunks
      event: token        — incremental response text token
      event: done         — final metadata (intent, agent_path, …)
      event: error        — something went wrong
    """
    messages = [{"role": m.role, "content": m.content} for m in request.history]

    async def event_stream():
        async for chunk in run_workflow_stream(
            query         = request.message,
            messages      = messages,
            patient_name  = request.patient_name,
            patient_phone = request.patient_phone,
        ):
            yield chunk

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control"              : "no-cache",
            "X-Accel-Buffering"          : "no",   # disable nginx buffering
            "Access-Control-Allow-Origin": "*",
        },
    )


# ─── Document Upload & Analysis ───────────────────────────────────────────────

@router.post("/api/upload-document", tags=["Documents"])
async def upload_document(
    file         : UploadFile = File(...),
    patient_name : str        = "",
    patient_phone: str        = "",
):
    """
    Upload a PDF/TXT document.
    - Adds chunks to the RAG knowledge base.
    - Runs the document_analysis_agent to extract structured insights.
    - Stores insights in PatientDocument linked to the patient.
    """
    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

    content = await file.read()

    # Extract text
    if file.filename.endswith(".pdf"):
        reader   = pypdf.PdfReader(io.BytesIO(content))
        doc_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        doc_text = content.decode("utf-8")

    # Add to RAG
    chunks = rag_service._chunk_text(doc_text, source=file.filename)
    if chunks:
        await rag_service._add_documents(chunks)

    # Run document analysis via the workflow (doc_analysis path)
    result = await run_workflow(
        query         = f"Analyse this uploaded document: {file.filename}",
        messages      = [],
        patient_name  = patient_name,
        patient_phone = patient_phone,
        doc_text      = doc_text,
        doc_filename  = file.filename,
    )

    return {
        "success"     : True,
        "filename"    : file.filename,
        "chunks_added": len(chunks),
        "analysis"    : result.get("doc_insights", {}),
    }


@router.post("/api/analyze-document", tags=["Documents"])
async def analyze_document(
    file         : UploadFile = File(...),
    patient_name : str        = "",
    patient_phone: str        = "",
):
    """
    Analyse an already-uploaded (or freshly uploaded) document.
    Stores insights per patient.
    """
    content = await file.read()

    if file.filename.endswith(".pdf"):
        reader   = pypdf.PdfReader(io.BytesIO(content))
        doc_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        doc_text = content.decode("utf-8")

    result = await run_workflow(
        query         = f"Analyse document: {file.filename}",
        messages      = [],
        patient_name  = patient_name,
        patient_phone = patient_phone,
        doc_text      = doc_text,
        doc_filename  = file.filename,
    )

    return {
        "success" : True,
        "filename": file.filename,
        "analysis": result.get("doc_insights", {}),
    }


# ─── Patient Documents ────────────────────────────────────────────────────────

@router.get("/api/patients/{phone}/documents", tags=["Documents"])
async def get_patient_documents(phone: str):
    """Return all stored document insights for a patient (by phone)."""
    async with AsyncSessionLocal() as db:
        res     = await db.execute(select(Patient).where(Patient.phone == phone))
        patient = res.scalar_one_or_none()
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")

        res  = await db.execute(
            select(PatientDocument).where(PatientDocument.patient_id == patient.id)
        )
        docs = res.scalars().all()

        return {
            "patient_name": patient.name,
            "phone"       : patient.phone,
            "documents"   : [
                {
                    "id"          : d.id,
                    "filename"    : d.filename,
                    "doc_type"    : d.doc_type,
                    "summary"     : d.summary,
                    "key_findings": json.loads(d.key_findings or "[]"),
                    "uploaded_at" : d.uploaded_at.isoformat(),
                }
                for d in docs
            ],
        }


# ─── Appointment REST APIs ────────────────────────────────────────────────────

@router.post("/api/appointments/slots", tags=["Appointments"])
async def get_slots(request: FetchSlotsRequest):
    return await fetch_slots(request.department, request.date)


@router.post("/api/appointments/book", tags=["Appointments"])
async def book(request: BookAppointmentRequest):
    from app.tools.appointment_tools import book_appointment as _book
    return await _book(**request.model_dump())


@router.post("/api/appointments/cancel", tags=["Appointments"])
async def cancel(request: CancelRequest):
    return await cancel_appointment(request.appointment_id, request.reason)


@router.post("/api/appointments/modify", tags=["Appointments"])
async def modify(request: ModifyRequest):
    return await modify_appointment(**request.model_dump())


@router.get("/api/appointments/{phone}", tags=["Appointments"])
async def get_appointments(phone: str):
    return await retrieve_appointments(phone=phone)


# ─── Knowledge Base ───────────────────────────────────────────────────────────

@router.get("/api/knowledge/stats", tags=["Knowledge Base"])
async def kb_stats():
    return {
        "total_documents" : rag_service.collection.count(),
        "collection_name" : settings.CHROMA_COLLECTION,
    }


@router.post("/api/knowledge/search", tags=["Knowledge Base"])
async def kb_search(query: dict):
    q    = query.get("query", "")
    docs = await rag_service.retrieve(q, n_results=5)
    return {"results": docs, "count": len(docs)}
