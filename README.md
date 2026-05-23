# 🏥 MedAssist AI — Healthcare Appointment Assistant

An AI-powered healthcare appointment assistant built with **Gemini**, **LangGraph multi-agent workflow**, **ChromaDB RAG**, and a **React + FastAPI** full-stack architecture.

---

## 🏗 Architecture

```
User Query
    │
    ▼
FastAPI Backend (/api/chat)
    │
    ▼
┌─────────────────────────────────────────┐
│         LangGraph Workflow              │
│                                         │
│  Router Agent ──────────────────────┐  │
│      │                              │  │
│      ├──► Appointment Agent         │  │
│      │       │                      │  │
│      │       ├─ fetch_slots()       │  │
│      │       ├─ book_appointment()  │  │
│      │       ├─ cancel_appt()       │  │
│      │       ├─ modify_appt()       │  │
│      │       └─ retrieve_appts()    │  │
│      │                              │  │
│      ├──► RAG Agent                 │  │
│      │       └─ ChromaDB Search     │  │
│      │                              │  │
│      └──► Summarization Agent       │  │
│                                     │  │
│  Response Generator ◄───────────────┘  │
└─────────────────────────────────────────┘
    │
    ▼
Chat Response + Agent Trace + Tool Calls
```

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Google Gemini 2.5 Flash |
| AI Framework | LangGraph + LangChain |
| Backend | FastAPI (Python 3.11) |
| Vector DB | ChromaDB |
| Database | PostgreSQL |
| Frontend | React + Vite |
| State Management | Zustand |
| Animations | Framer Motion |

---

## 📋 Prerequisites

- Python 3.11+
- Node.js 20+
- PostgreSQL 14+ (or Docker)
- Google Gemini API Key ([Get one here](https://aistudio.google.com/app/apikey))

---

## 🚀 Quick Start (Docker — Recommended)

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd healthcare-assistant

# 2. Set your Gemini API key
echo "GEMINI_API_KEY=your_key_here" > .env

# 3. Start everything
docker-compose up --build

# 4. Open the app
open http://localhost:5173
# API docs at http://localhost:8000/docs
```

---

## 🔧 Manual Setup

### Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY and DATABASE_URL

# Create PostgreSQL database
createdb healthcare_db

# Run the server
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend

# Install dependencies
npm install

# Configure environment (optional — defaults to localhost:8000)
echo "VITE_API_URL=http://localhost:8000" > .env

# Start development server
npm run dev
# Open http://localhost:5173
```

---

## 📡 API Reference

Full interactive docs at: `http://localhost:8000/docs`

### Core Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | Main AI chat — runs full multi-agent workflow |
| POST | `/api/upload-document` | Upload PDF/TXT to RAG knowledge base |
| POST | `/api/analyze-document` | Analyze uploaded document with Gemini |
| POST | `/api/appointments/slots` | Fetch available slots |
| POST | `/api/appointments/book` | Book appointment |
| POST | `/api/appointments/cancel` | Cancel appointment |
| POST | `/api/appointments/modify` | Reschedule appointment |
| GET | `/api/appointments/{phone}` | Get appointments by phone |
| GET | `/api/knowledge/stats` | Knowledge base statistics |

### Chat Request Example

```json
POST /api/chat
{
  "message": "I want to book a cardiology appointment for tomorrow at 10 AM",
  "history": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi! How can I help?"}
  ]
}
```

### Chat Response

```json
{
  "response": "I've booked your appointment with Dr. Priya Sharma...",
  "intent": "appointment_booking",
  "agent_path": ["router_agent", "appointment_agent", "response_generator"],
  "tool_calls": [
    {
      "tool": "book_appointment",
      "status": "done",
      "result": { "success": true, "appointment_id": 1, ... }
    }
  ],
  "rag_context": [...],
  "language": "en"
}
```

---

## 🤖 Multi-Agent Workflow

### Agents

| Agent | Role |
|-------|------|
| **Router Agent** | Detects intent, language, extracts entities from query |
| **Appointment Agent** | Calls appointment tools (book/cancel/modify/retrieve) |
| **RAG Agent** | Retrieves relevant info from ChromaDB knowledge base |
| **Summarization Agent** | Summarizes conversation history |
| **Response Generator** | Generates final natural language response |

### Intent Classification

- `appointment_booking` → Appointment Agent → Response
- `appointment_cancel` → Appointment Agent → Response
- `appointment_modify` → Appointment Agent → Response
- `appointment_retrieve` → Appointment Agent → Response
- `healthcare_faq` → Appointment Agent + RAG Agent → Response
- `summarize` → Summarization Agent → Response
- `general_chat` → Response Generator directly

---

## 🔍 RAG Pipeline

1. On startup, documents from `backend/data/knowledge_base/` are chunked and embedded using Gemini's `embedding-001` model
2. Chunks are stored in ChromaDB with cosine similarity index
3. On each healthcare FAQ query, relevant chunks are retrieved (top-4) and passed to the response generator as context

### Adding Knowledge Base Documents

Drop `.pdf` or `.txt` files into `backend/data/knowledge_base/` before starting the server, or upload via the UI during runtime.

---

## 🌍 Multilingual Support

The assistant supports Hindi, Tamil, Telugu, Malayalam, Marathi, Bengali, Gujarati, and Punjabi. The Router Agent auto-detects language and the Response Generator replies in the same language.

Examples:
- "मुझे कार्डियोलॉजी में अपॉइंटमेंट चाहिए" → Books in Hindi
- "என் appointment history காட்டு" → Responds in Tamil

---

## 📄 Document Analysis

Upload lab reports, prescriptions, or any medical PDFs. The system will:
1. Add the document to the RAG knowledge base
2. Analyze it with Gemini and extract key information
3. Allow you to ask questions about it in subsequent chat messages

---

## 🧩 Available Departments

- Cardiology ❤️
- Orthopedics 🦴
- Neurology 🧠
- Pediatrics 👶
- Dermatology
- General Medicine 💊
- ENT
- Gynecology

---

## 📁 Project Structure

```
healthcare-assistant/
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   │   └── workflow.py        # LangGraph multi-agent workflow
│   │   ├── core/
│   │   │   └── config.py          # Settings
│   │   ├── db/
│   │   │   └── database.py        # SQLAlchemy models + PostgreSQL
│   │   ├── services/
│   │   │   └── rag_service.py     # ChromaDB + Gemini embeddings RAG
│   │   ├── tools/
│   │   │   └── appointment_tools.py # Tool/function calling layer
│   │   └── main.py                # FastAPI app
│   ├── data/
│   │   └── knowledge_base/        # Drop documents here
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AgentWorkflow.jsx  # Workflow visualization
│   │   │   ├── ChatInterface.jsx  # Main chat UI
│   │   │   ├── ChatMessage.jsx    # Message bubbles
│   │   │   ├── DocumentPanel.jsx  # Document upload
│   │   │   └── Sidebar.jsx        # Quick actions
│   │   ├── services/
│   │   │   └── api.js             # Axios API client
│   │   ├── store/
│   │   │   └── chatStore.js       # Zustand state
│   │   └── styles/
│   │       └── global.css
│   ├── vite.config.js
│   └── Dockerfile
└── docker-compose.yml
```

---

## 🎥 Demo Scenarios

```bash
# 1. Book an appointment
"I want to book a cardiology appointment for Monday at 10 AM. 
 My name is Priya and my phone is 9876543210."

# 2. Retrieve appointments
"Show my appointments for phone 9876543210"

# 3. Cancel appointment
"Cancel appointment number 1"

# 4. Health FAQ (triggers RAG)
"What should I bring to my first hospital visit?"

# 5. Emergency info
"What are the emergency services available?"

# 6. Hindi query
"मुझे कल सुबह 11 बजे डॉक्टर से मिलना है। अपॉइंटमेंट बुक करें।"

# 7. Document upload
# Upload a PDF lab report → Get AI analysis + add to knowledge base
```

---

## ⚙️ Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GEMINI_API_KEY` | ✅ | — | Google Gemini API key |
| `DATABASE_URL` | ✅ | — | PostgreSQL connection string |
| `CHROMA_PERSIST_DIR` | ❌ | `./data/chroma_db` | ChromaDB storage path |
| `KNOWLEDGE_BASE_DIR` | ❌ | `./data/knowledge_base` | Documents directory |
| `GEMINI_MODEL` | ❌ | `gemini-2.5-flash` | Gemini model name |
| `DEBUG` | ❌ | `true` | Enable debug logging |
