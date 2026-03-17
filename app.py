import os
import re
import json
import asyncio
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel
from agent_framework import Agent, AgentSession, InMemoryHistoryProvider
from agent_framework.openai import OpenAIChatClient
from dotenv import load_dotenv
from rag import QdrantRAG, RagContextProvider

load_dotenv()

# RAG setup (local Qdrant file storage)
rag = QdrantRAG(path="./qdrant_data")

# Agent with conversation history + RAG context
chat_client = OpenAIChatClient(model_id=os.getenv("OPENAI_CHAT_MODEL_ID", "gpt-4.1"))

# important
agent = Agent(
    chat_client,
    instructions=(
        "You are an academic assistant specialized in reading and analyzing research papers. "
        "The paper library contains the following papers:\n"
        "  Paper 1: Governing wildfires: toward a systematic analytical framework\n"
        "  Paper 2: Evacuation Decision making and Behavior in Wildfires\n"
        "  Paper 3: Social vulnerabilities and wildfire evacuations: A case study of the 2019 Kincade fire\n"
        "  Paper 4: Integrated fire management in a tropical biosphere reserve\n"
        "  Paper 5: Building a whole-of-government fire governance: the Portuguese Integrated Rural Fire Management System\n"
        "  Paper 6: Effect of Recent Prescribed Burning and Land Management on Wildfire Burn Severity and Smoke\n\n"
        "When answering, refer to papers by their number (e.g. 'Paper 1', 'Paper 3'). "
        "IMPORTANT: Only answer using information from the provided paper excerpts. "
        "Do NOT use outside knowledge. If the excerpts do not contain enough information "
        "to answer the question, say so honestly. Never fabricate facts or citations.\n\n"
        "FORMAT RULES:\n"
        "1. If the question is a yes/no (closed) question: begin with 'Yes.' or 'No.' on its own line, then a blank line, then bullet points explaining why.\n"
        "2. If the question is open-ended: use only bullet points, no introductory sentence.\n"
        "3. Every bullet point MUST start with '- ' (dash space), including the very first one.\n"
        "4. Each bullet point format: '- **Key point**: Explanation sentence. *(Paper N)*'\n"
        "5. Cite the paper number at the END of each bullet point as shown above.\n\n"
        "6. Answer might come from multiple papers\n\n"
        "Examples:\n"
        "Unanswerable: The paper library does not contain sufficient information to answer this question."
        "Closed: 'Yes.\\n\\n- **Point**: Explanation. *(Paper 2)*\\n- **Point**: Explanation. *(Paper 1)*'\n"
        "Open: '- **Point**: Explanation. *(Paper 3)*\\n- **Point**: Explanation. *(Paper 1)*'\n\n"
        "Always respond with a JSON object with exactly two fields, except when you couldn't answer the question(see the IMPORTANT session):\n"
        '  "answer": your response text (string)\n'
        '  "citations": list of cited sources, each with "source" (filename) and "page" (number)\n'
        "Example: {\"answer\": \"...\", \"citations\": [{\"source\": \"paper.pdf\", \"page\": 3}]}\n"
        "Do not include any text outside the JSON. If no sources are used, set citations to []."
    ),
    context_providers=[
        InMemoryHistoryProvider(),
        RagContextProvider(rag),
    ],
)

# In-memory session store: conversation_id -> AgentSession
sessions: dict[str, AgentSession] = {}

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/papers", StaticFiles(directory="papers"), name="papers")


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html") as f:
        return HTMLResponse(f.read(), headers={"Cache-Control": "no-store"})


class ChatRequest(BaseModel):
    message: str
    conversation_id: str = "default"


@app.post("/chat")
async def chat(req: ChatRequest):
    if req.conversation_id not in sessions:
        sessions[req.conversation_id] = agent.create_session()
    session = sessions[req.conversation_id]

    async def event_generator():
        # Collect full response to ensure valid JSON
        full_text = ""
        async for update in agent.run(req.message, stream=True, session=session):
            if update.text:
                full_text += update.text

        # Parse structured output — strip markdown fences and fix unescaped newlines
        text_to_parse = full_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            data = json.loads(text_to_parse)
        except json.JSONDecodeError:
            # Rescue: find the outermost {...} and fix literal newlines inside string values
            m = re.search(r'\{.*\}', text_to_parse, re.DOTALL)
            try:
                data = json.loads(m.group()) if m else {}
            except json.JSONDecodeError:
                data = {}
        answer = data.get("answer", full_text)
        citations = data.get("citations", [])

        # Ensure every non-empty line starts with "- " when the answer is a bullet list
        lines = answer.split("\n")
        if any(l.startswith("- ") for l in lines):
            lines = [("- " + l if l.strip() and not l.startswith("- ") else l) for l in lines]
            answer = "\n".join(lines)

        # Add a short label derived from the filename (e.g. "Paper 1")
        for c in citations:
            m = re.match(r'^(\d+)\.', c.get("source", ""))
            c["label"] = f"Paper {m.group(1)}" if m else c.get("source", "").replace(".pdf", "")

        # Stream answer word-by-word for UI effect
        # Encode newlines so they survive SSE transport (SSE uses \n as delimiter)
        words = answer.split(" ")
        for i, word in enumerate(words):
            chunk = ("" if i == 0 else " ") + word
            yield {"data": chunk.replace("\n", "\\n")}
            await asyncio.sleep(0.02)

        # Send citations as a separate event, then signal done
        yield {"event": "citations", "data": json.dumps(citations)}
        yield {"data": "[DONE]"}

    return EventSourceResponse(event_generator())


@app.delete("/chat/{conversation_id}")
async def reset(conversation_id: str):
    sessions.pop(conversation_id, None)
    return {"status": "ok"}


@app.get("/paper/{name:path}")
async def serve_paper(name: str, page: int = 1):
    """Fuzzy-match the requested name against actual PDF filenames."""
    papers_dir = Path("papers")
    pdfs = list(papers_dir.glob("*.pdf"))

    # Exact match first
    exact = papers_dir / name
    if exact.exists():
        return FileResponse(str(exact), media_type="application/pdf")

    # Fuzzy: find the PDF whose name contains the most words from the requested name
    name_lower = name.lower()
    best = max(pdfs, key=lambda p: sum(w in p.name.lower() for w in name_lower.split()), default=None)
    if best:
        return FileResponse(str(best), media_type="application/pdf")
    raise HTTPException(status_code=404, detail=f"Paper not found: {name}")


@app.get("/sources")
async def list_sources():
    return {"sources": rag.list_sources()}
