"""
LangGraph Multi-Agent Workflow  (v2)
=====================================
Flow:
  router_agent
      │
      ├─► appointment_agent ──► rag_agent ──► response_generator
      │
      ├─► rag_agent ──────────────────────► response_generator
      │
      ├─► document_analysis_agent ────────► response_generator
      │
      ├─► summarization_agent ────────────► response_generator
      │
      └─► response_generator  (general_chat / greeting)

Key design:
  • route_after_appointment removed — appointment_agent always feeds rag_agent.
  • document_analysis_agent stores insights per patient in DB.
  • greeting intent handled directly by response_generator.
  • Last 3 conversation turns (6 messages) are injected into BOTH the router
    and the response_generator so follow-up queries resolve correctly.
  • Streaming driven by run_workflow_stream via astream_events.
"""
from __future__ import annotations

import json
import re
from typing import TypedDict, Literal, Any, AsyncGenerator

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from loguru import logger

from app.core.config import settings
from app.services.rag_service import rag_service
from app.tools.appointment_tools import (
    fetch_slots, book_appointment, cancel_appointment,
    modify_appointment, retrieve_appointments, summarize_conversation,
)


# ─── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages        : list[dict]   # full chat history (role/content dicts)
    query           : str          # current user query
    intent          : str          # router decision
    agent_path      : list[str]    # execution trace
    tool_calls      : list[dict]   # tool invocations + results
    rag_context     : list[dict]   # retrieved docs
    final_response  : str          # answer sent to user
    language        : str          # detected language
    extracted_info  : dict         # entities from router
    patient_name    : str          # resolved from session / query
    patient_phone   : str          # resolved from session / query
    doc_text        : str          # raw text of uploaded doc (doc-analysis flow)
    doc_filename    : str          # filename of uploaded doc
    doc_insights    : dict         # structured analysis result
    error           : str | None


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        google_api_key="AIzaSyAnZwle1wInf8eVy3mzuRFjbiMJXR00fzs",
        temperature=temperature,
    )


def _last_n_turns(messages: list[dict], n: int = 3) -> list[HumanMessage | AIMessage]:
    """
    Return the last `n` conversation *turns* (each turn = 1 user + 1 assistant message)
    as LangChain message objects, preserving role order.
    `n=3` → up to 6 messages (3 user + 3 assistant).
    """
    # Take the last 2*n messages so we get n complete turns
    recent = messages[-(2 * n):] if len(messages) > 2 * n else messages
    result = []
    for m in recent:
        if m.get("role") == "user":
            result.append(HumanMessage(content=m["content"]))
        elif m.get("role") == "assistant":
            result.append(AIMessage(content=m["content"]))
    return result


def _history_text(messages: list[dict], n: int = 3) -> str:
    """
    Compact text representation of the last n turns, used inside prompts
    that can't take structured message objects.
    """
    recent = messages[-(2 * n):] if len(messages) > 2 * n else messages
    if not recent:
        return ""
    lines = [f"{m['role'].upper()}: {m['content']}" for m in recent]
    return "\n".join(lines)


# ─── Agent 1: Router ──────────────────────────────────────────────────────────

ROUTER_SYSTEM = """You are a healthcare AI assistant router. Your job is to classify the user's
latest message given the recent conversation context, and extract any relevant entities.

Intents:
  appointment_booking   – patient wants to book a new appointment
  appointment_cancel    – patient wants to cancel an appointment
  appointment_modify    – patient wants to reschedule / change an appointment
  appointment_retrieve  – patient wants to view their appointments
  healthcare_faq        – general health question, department info, hospital policy
  document_analysis     – patient uploaded / is asking about a medical document
  summarize             – patient wants a summary of the conversation
  greeting              – hello / hi / introductory message
  general_chat          – anything else

Extract any of these entities if mentioned (in query OR recent context):
  patient_name, phone, email, department, doctor_name, date, time_slot, appointment_id, notes

Respond ONLY with valid JSON — no markdown, no explanation:
{
  "intent": "...",
  "language": "en",
  "extracted_info": {}
}"""

ROUTER_USER = """Recent conversation (last 3 turns):
{history}

Current query: {query}"""


async def router_agent(state: AgentState) -> AgentState:
    logger.info("[Router] Analysing query …")
    state["agent_path"].append("router_agent")
    llm = get_llm(temperature=0.1)

    history_text = _history_text(state["messages"], n=3)

    messages_to_llm = [
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=ROUTER_USER.format(
            history=history_text or "(no prior conversation)",
            query=state["query"],
        )),
    ]

    response = await llm.ainvoke(messages_to_llm)
    try:
        text  = response.content.strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        parsed = json.loads(match.group() if match else text)
        state["intent"]         = parsed.get("intent", "general_chat")
        state["language"]       = parsed.get("language", "en")
        state["extracted_info"] = parsed.get("extracted_info", {})

        # Promote patient identity into top-level state fields
        info = state["extracted_info"]
        if info.get("patient_name") and not state.get("patient_name"):
            state["patient_name"] = info["patient_name"]
        if info.get("phone") and not state.get("patient_phone"):
            state["patient_phone"] = info["phone"]

    except Exception as exc:
        logger.warning(f"[Router] Parse error: {exc}")
        state["intent"]         = "general_chat"
        state["language"]       = "en"
        state["extracted_info"] = {}

    logger.info(f"[Router] intent={state['intent']}  lang={state['language']}")
    return state


# ─── Agent 2: RAG / Retrieval ─────────────────────────────────────────────────

async def rag_agent(state: AgentState) -> AgentState:
    logger.info("[RAG] Retrieving documents …")
    state["agent_path"].append("rag_agent")

    query = state["query"]
    if state.get("patient_name"):
        query = f"{query} (patient: {state['patient_name']})"

    docs = await rag_service.retrieve(query, n_results=4)
    state["rag_context"] = docs
    logger.info(f"[RAG] Retrieved {len(docs)} chunks")
    return state


# ─── Agent 3: Appointment ─────────────────────────────────────────────────────

async def appointment_agent(state: AgentState) -> AgentState:
    logger.info(f"[Appointment] intent={state['intent']}")
    state["agent_path"].append("appointment_agent")

    intent = state["intent"]
    info   = {**state["extracted_info"]}

    # Prefer state-level patient identity (set during onboarding)
    if state.get("patient_name"):
        info.setdefault("patient_name", state["patient_name"])
    if state.get("patient_phone"):
        info.setdefault("phone", state["patient_phone"])

    tool_result = None
    tool_name   = None

    try:
        if intent == "appointment_booking":
            if not info.get("time_slot") or not info.get("department"):
                tool_name   = "fetch_slots"
                tool_result = await fetch_slots(
                    info.get("department", "General Medicine"),
                    info.get("date", "tomorrow"),
                )
            else:
                tool_name   = "book_appointment"
                tool_result = await book_appointment(
                    patient_name     = info.get("patient_name", "Patient"),
                    phone            = info.get("phone", "0000000000"),
                    department       = info.get("department", "General Medicine"),
                    doctor_name      = info.get("doctor_name", "Dr. To Be Assigned"),
                    appointment_date = info.get("date", ""),
                    time_slot        = info.get("time_slot", ""),
                    notes            = info.get("notes", ""),
                )

        elif intent == "appointment_cancel":
            tool_name   = "cancel_appointment"
            tool_result = await cancel_appointment(int(info.get("appointment_id", 0)))

        elif intent == "appointment_modify":
            tool_name   = "modify_appointment"
            tool_result = await modify_appointment(
                appointment_id = int(info.get("appointment_id", 0)),
                new_date       = info.get("date"),
                new_time_slot  = info.get("time_slot"),
                new_doctor     = info.get("doctor_name"),
            )

        elif intent == "appointment_retrieve":
            tool_name   = "retrieve_appointments"
            tool_result = await retrieve_appointments(
                phone = info.get("phone"),
                email = info.get("email"),
            )

        elif intent == "healthcare_faq":
            tool_name   = "fetch_slots"
            tool_result = await fetch_slots(
                info.get("department", "General Medicine"),
                info.get("date", "today"),
            )

        if tool_name and tool_result is not None:
            state["tool_calls"].append({"tool": tool_name, "status": "done", "result": tool_result})

    except Exception as exc:
        logger.error(f"[Appointment] Error: {exc}")
        tool_result = {"success": False, "message": str(exc)}
        if tool_name:
            state["tool_calls"].append({"tool": tool_name, "status": "error", "result": tool_result})

    state["extracted_info"]["_tool_result"] = tool_result
    return state


# ─── Agent 4: Document Analysis ───────────────────────────────────────────────

DOC_ANALYSIS_PROMPT = """You are a medical document analyser. Analyse the document and respond ONLY with valid JSON:
{{
  "doc_type": "lab report | prescription | discharge summary | imaging report | other",
  "summary": "2-3 sentence plain-language summary",
  "key_findings": ["finding 1", "finding 2", "…"],
  "important_values": {{"test_name": "value with unit", "…": "…"}},
  "dates": ["any dates found"],
  "recommendations": ["any follow-up advice or recommendations found in the doc"]
}}

Document filename: {filename}
Document content (first 4000 chars):
{text}
"""

async def document_analysis_agent(state: AgentState) -> AgentState:
    logger.info("[DocAnalysis] Analysing uploaded document …")
    state["agent_path"].append("document_analysis_agent")

    doc_text     = state.get("doc_text", "")
    doc_filename = state.get("doc_filename", "document")

    if not doc_text.strip():
        state["doc_insights"] = {"error": "No document text available"}
        state["tool_calls"].append({
            "tool": "document_analysis", "status": "error",
            "result": {"success": False, "message": "No document text provided"},
        })
        return state

    llm    = get_llm(temperature=0.1)
    prompt = DOC_ANALYSIS_PROMPT.format(filename=doc_filename, text=doc_text[:4000])

    try:
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        text     = response.content.strip()
        match    = re.search(r'\{.*\}', text, re.DOTALL)
        insights = json.loads(match.group() if match else text)
    except Exception as exc:
        logger.error(f"[DocAnalysis] Parse error: {exc}")
        insights = {
            "doc_type": "unknown",
            "summary": response.content if "response" in dir() else "Analysis failed",
            "key_findings": [],
        }

    state["doc_insights"] = insights

    # Persist insights linked to the patient
    if state.get("patient_name") or state.get("patient_phone"):
        try:
            from app.db.database import AsyncSessionLocal, PatientDocument, Patient
            from sqlalchemy import select

            async with AsyncSessionLocal() as db:
                patient = None
                if state.get("patient_phone"):
                    res     = await db.execute(select(Patient).where(Patient.phone == state["patient_phone"]))
                    patient = res.scalar_one_or_none()
                if not patient and state.get("patient_name"):
                    res     = await db.execute(select(Patient).where(Patient.name == state["patient_name"]))
                    patient = res.scalar_one_or_none()
                if not patient:
                    patient = Patient(
                        name  = state.get("patient_name", "Unknown"),
                        phone = state.get("patient_phone"),
                    )
                    db.add(patient)
                    await db.flush()

                doc_record = PatientDocument(
                    patient_id   = patient.id,
                    filename     = doc_filename,
                    doc_type     = insights.get("doc_type"),
                    summary      = insights.get("summary"),
                    key_findings = json.dumps(insights.get("key_findings", [])),
                    raw_text     = doc_text[:8000],
                )
                db.add(doc_record)
                await db.commit()
                logger.info(f"[DocAnalysis] Saved document insights for patient {patient.id}")

        except Exception as exc:
            logger.error(f"[DocAnalysis] DB save error: {exc}")

    state["tool_calls"].append({
        "tool"  : "document_analysis",
        "status": "done",
        "result": {"success": True, "filename": doc_filename, "insights": insights},
    })

    # Ingest into RAG so patient can ask follow-up questions about the doc
    try:
        chunks = rag_service._chunk_text(doc_text, source=doc_filename)
        if chunks:
            await rag_service._add_documents(chunks)
    except Exception as exc:
        logger.warning(f"[DocAnalysis] RAG ingest error: {exc}")

    return state


# ─── Agent 5: Summarization ───────────────────────────────────────────────────

async def summarization_agent(state: AgentState) -> AgentState:
    logger.info("[Summarization] Summarising conversation …")
    state["agent_path"].append("summarization_agent")

    if not state["messages"]:
        result = {"success": True, "summary": "No conversation history yet."}
    else:
        llm     = get_llm(temperature=0.3)
        history = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in state["messages"][-20:]
        )
        resp   = await llm.ainvoke([
            SystemMessage(content="Summarise this patient–assistant conversation concisely."),
            HumanMessage(content=history),
        ])
        result = {"success": True, "summary": resp.content, "message_count": len(state["messages"])}

    state["tool_calls"].append({"tool": "summarize_conversation", "status": "done", "result": result})
    state["extracted_info"]["_summary"] = result.get("summary", "")
    return state


# ─── Agent 6: Response Generator ─────────────────────────────────────────────

RESPONSE_SYSTEM = """You are MedAssist AI, a warm, professional healthcare appointment assistant.

Guidelines:
- Respond in {language} language
- Be empathetic and concise; use relevant emojis sparingly
- For appointments: confirm all details clearly
- For health questions: be helpful but always recommend consulting a doctor for personal advice
- Never fabricate diagnoses or test values
- If this is a greeting or the patient identity is not yet known, warmly ask for the patient's
  full name and phone number so you can pull up their history and help them better.
- If patient context (name/phone) is available, personalise the response.
- Use the conversation history to resolve references like "that appointment", "the same time",
  "cancel it", etc. — treat the history as ground truth for follow-ups.
"""

async def response_generator(state: AgentState) -> AgentState:
    logger.info("[Response] Generating final response …")
    state["agent_path"].append("response_generator")
    llm = get_llm(temperature=0.7)

    # ── Context blocks ────────────────────────────────────────────────────────
    tool_text = ""
    if state["tool_calls"]:
        last = state["tool_calls"][-1]
        tool_text = (
            f"\nTool used: {last['tool']}\n"
            f"Result:\n{json.dumps(last.get('result', {}), indent=2)}"
        )

    rag_text = ""
    if state["rag_context"]:
        rag_text = "\nRelevant knowledge base excerpts:\n" + "\n".join(
            f"- {d['content'][:300]}" for d in state["rag_context"][:3]
        )

    doc_text = ""
    if state.get("doc_insights"):
        doc_text = f"\nDocument analysis result:\n{json.dumps(state['doc_insights'], indent=2)}"

    patient_ctx = ""
    if state.get("patient_name") or state.get("patient_phone"):
        patient_ctx = (
            f"\nPatient — Name: {state.get('patient_name', 'unknown')}, "
            f"Phone: {state.get('patient_phone', 'unknown')}"
        )

    # ── Last 3 turns as structured messages ───────────────────────────────────
    # These go BEFORE the final user_prompt so the LLM sees them as actual
    # conversation turns, not just a text block — gives the best context window.
    history_msgs = _last_n_turns(state["messages"], n=3)

    # ── Assemble and call ─────────────────────────────────────────────────────
    system = RESPONSE_SYSTEM.format(language=state.get("language", "en"))

    user_prompt = (
        f"Current query: {state['query']}"
        f"{patient_ctx}"
        f"{tool_text}"
        f"{rag_text}"
        f"{doc_text}"
        "\n\nProvide a complete, helpful response."
    )

    llm_messages = (
        [SystemMessage(content=system)]
        + history_msgs                   # ← last 3 turns injected here
        + [HumanMessage(content=user_prompt)]
    )

    response = await llm.ainvoke(llm_messages)
    state["final_response"] = response.content
    return state


# ─── Routing ──────────────────────────────────────────────────────────────────

def route_after_router(state: AgentState) -> Literal[
    "appointment_agent",
    "rag_agent",
    "document_analysis_agent",
    "summarization_agent",
    "response_generator",
]:
    intent = state["intent"]
    if intent in ("appointment_booking", "appointment_cancel",
                  "appointment_modify", "appointment_retrieve", "healthcare_faq"):
        return "appointment_agent"
    if intent == "document_analysis":
        return "document_analysis_agent"
    if intent == "summarize":
        return "summarization_agent"
    if intent in ("general_chat", "greeting"):
        return "response_generator"
    return "rag_agent"


# ─── Build Graph ──────────────────────────────────────────────────────────────

def build_workflow() -> StateGraph:
    wf = StateGraph(AgentState)

    wf.add_node("router_agent",            router_agent)
    wf.add_node("appointment_agent",       appointment_agent)
    wf.add_node("rag_agent",               rag_agent)
    wf.add_node("document_analysis_agent", document_analysis_agent)
    wf.add_node("summarization_agent",     summarization_agent)
    wf.add_node("response_generator",      response_generator)

    wf.set_entry_point("router_agent")

    wf.add_conditional_edges("router_agent", route_after_router, {
        "appointment_agent"       : "appointment_agent",
        "rag_agent"               : "rag_agent",
        "document_analysis_agent" : "document_analysis_agent",
        "summarization_agent"     : "summarization_agent",
        "response_generator"      : "response_generator",
    })

    # appointment always → rag → response (no conditional branching)
    wf.add_edge("appointment_agent",       "rag_agent")
    wf.add_edge("rag_agent",               "response_generator")
    wf.add_edge("document_analysis_agent", "response_generator")
    wf.add_edge("summarization_agent",     "response_generator")
    wf.add_edge("response_generator",      END)

    return wf.compile()


_workflow = None

def get_workflow():
    global _workflow
    if _workflow is None:
        _workflow = build_workflow()
    return _workflow


# ─── Non-streaming run ────────────────────────────────────────────────────────

async def run_workflow(
    query        : str,
    messages     : list[dict],
    patient_name : str = "",
    patient_phone: str = "",
    doc_text     : str = "",
    doc_filename : str = "",
) -> dict:
    workflow = get_workflow()
    initial: AgentState = {
        "messages"      : messages,
        "query"         : query,
        "intent"        : "",
        "agent_path"    : [],
        "tool_calls"    : [],
        "rag_context"   : [],
        "final_response": "",
        "language"      : "en",
        "extracted_info": {},
        "patient_name"  : patient_name,
        "patient_phone" : patient_phone,
        "doc_text"      : doc_text,
        "doc_filename"  : doc_filename,
        "doc_insights"  : {},
        "error"         : None,
    }
    try:
        result = await workflow.ainvoke(initial)
        return {
            "response"    : result["final_response"],
            "intent"      : result["intent"],
            "agent_path"  : result["agent_path"],
            "tool_calls"  : result["tool_calls"],
            "rag_context" : result["rag_context"],
            "language"    : result["language"],
            "doc_insights": result.get("doc_insights", {}),
        }
    except Exception as exc:
        logger.error(f"Workflow error: {exc}")
        return {
            "response"    : f"I encountered an error. Please try again. ({exc})",
            "intent"      : "error",
            "agent_path"  : ["error"],
            "tool_calls"  : [],
            "rag_context" : [],
            "language"    : "en",
            "doc_insights": {},
        }


# ─── Streaming run (SSE) ──────────────────────────────────────────────────────

async def run_workflow_stream(
    query        : str,
    messages     : list[dict],
    patient_name : str = "",
    patient_phone: str = "",
    doc_text     : str = "",
    doc_filename : str = "",
) -> AsyncGenerator[str, None]:
    """
    Yields Server-Sent Event strings.

    Event types:
      agent_start  – a node began executing
      tool_call    – tool invocation + result
      rag_context  – RAG retrieval complete
      token        – incremental response token
      done         – final metadata
      error        – exception
    """

    def sse(event: str, data: Any) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    workflow = get_workflow()
    initial: AgentState = {
        "messages"      : messages,
        "query"         : query,
        "intent"        : "",
        "agent_path"    : [],
        "tool_calls"    : [],
        "rag_context"   : [],
        "final_response": "",
        "language"      : "en",
        "extracted_info": {},
        "patient_name"  : patient_name,
        "patient_phone" : patient_phone,
        "doc_text"      : doc_text,
        "doc_filename"  : doc_filename,
        "doc_insights"  : {},
        "error"         : None,
    }

    try:
        async for event in workflow.astream_events(initial, version="v2"):
            kind = event.get("event", "")
            name = event.get("name", "")

            if kind == "on_chain_start" and name in (
                "router_agent", "appointment_agent", "rag_agent",
                "document_analysis_agent", "summarization_agent", "response_generator",
            ):
                yield sse("agent_start", {"agent": name})

            elif kind == "on_chain_end" and name == "appointment_agent":
                output = event.get("data", {}).get("output", {})
                for tc in output.get("tool_calls", []):
                    yield sse("tool_call", tc)

            elif kind == "on_chain_end" and name == "document_analysis_agent":
                output = event.get("data", {}).get("output", {})
                for tc in output.get("tool_calls", []):
                    yield sse("tool_call", tc)

            elif kind == "on_chain_end" and name == "rag_agent":
                output = event.get("data", {}).get("output", {})
                docs   = output.get("rag_context", [])
                if docs:
                    yield sse("rag_context", {"docs": docs})

            elif kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield sse("token", {"text": chunk.content})

            elif kind == "on_chain_end" and name == "LangGraph":
                output = event.get("data", {}).get("output", {})
                yield sse("done", {
                    "intent"      : output.get("intent", ""),
                    "agent_path"  : output.get("agent_path", []),
                    "tool_calls"  : output.get("tool_calls", []),
                    "rag_context" : output.get("rag_context", []),
                    "language"    : output.get("language", "en"),
                    "doc_insights": output.get("doc_insights", {}),
                    "response"    : output.get("final_response", ""),
                })

    except Exception as exc:
        logger.error(f"Stream workflow error: {exc}")
        yield sse("error", {"message": str(exc)})