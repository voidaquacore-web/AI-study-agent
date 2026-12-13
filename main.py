from dotenv import load_dotenv
import json
import os
import sqlite3
from io import BytesIO
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from groq import Groq
from pypdf import PdfReader

_ = load_dotenv()

app = FastAPI(title='AI Study Notes Summarizer')

DB_PATH = 'study_history.db'
MAX_CHARS = 12000


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        _ = conn.execute(""" 
             CREATE TABLE IF NOT EXISTS documents (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             filename TEXT NOT NULL,
             topic_title TEXT NOT NULL,
             summary_json TEXT NOT NULL,
             mcqs_json TEXT NOT NULL,
             score INTEGER DEFAULT NULL,
             created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
             )
        """)
        conn.commit()


init_db()


class ScorePayload(BaseModel):
    id: int
    score: int


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    if not os.path.exists('index.html'):
        return 'lul over'
    with open('index.html', 'r', encoding='utf-8') as f:
        return f.read()


@app.post('/api/process')
async def process_document(file: UploadFile = File(...)):
    filename = file.filename or 'untitled'
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ('.pdf', '.txt'):
        raise HTTPException(
            status_code=400,
            detail='Invaild file type. Only .pdf and .txt are supported.'
        )
    raw_bytes = await file.read()
    extracted_text = ''

    try:
        if ext == '.pdf':
            reader = PdfReader(BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            extracted_text = "\n".join(pages)
        else:
            extracted_text = raw_bytes.decode('utf-8', errors='ignore')
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Failed to parse file: {str(e)}")

    cleaned_text = ' '.join(extracted_text.split()).strip()
    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail='No readable text found (empty or scanned PDF)'
        )
    trimmed_text = cleaned_text[:MAX_CHARS]

    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        raise HTTPException(
            status_code=502,
            detail='API KEY is not configured.'
        )
    system_prompt = (
        "You are an academic study assistant. Analyze the provided study notes and return ONLY valid JSON "
        "matching this exact example structure:\n"
        "{\n"
        '  "topic_title": "Operating System Scheduling",\n'
        '  "summary": [\n'
        '    "First key takeaway.",\n'
        '    "Second key takeaway.",\n'
        '    "Third key takeaway.",\n'
        '    "Fourth key takeaway.",\n'
        '    "Fifth key takeaway."\n'
        "  ],\n"
        '  "mcqs": [\n'
        "    {\n"
        '      "question": "Which scheduling algorithm can cause starvation?",\n'
        '      "options": ["Round Robin", "FIFO", "Shortest Job First", "FCFS"],\n'
        '      "answer_index": 2,\n'
        '      "explanation": "SJF continuously favors shorter jobs, starving longer processes."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules: Provide exactly 5 strings in 'summary' and exactly 5 objects in 'mcqs'. "
        "Each 'options' field MUST be a JSON array of 4 strings. 'answer_index' MUST be an integer (0, 1, 2, or 3)."
    )

    try:
        client = Groq(api_key=api_key)
        chat_completion = client.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': f"Study Notes: \n{trimmed_text}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.3
        )

        ai_raw = chat_completion.choices[0].message.content or "{}"
        ai_data = json.loads(ai_raw)

        topic_title = str(ai_data.get('topic_title', filename))
        summary = ai_data.get('summary', [])[:5]
        mcqs = ai_data.get('mcqs', [])[:5]

        normalized_mcqs = []
        for q in mcqs:
            raw_opts = q.get("options") or q.get("choices") or q.get("answers")
            if isinstance(raw_opts, dict):
                opts = list(raw_opts.values())
            elif isinstance(raw_opts, list):
                opts = raw_opts
            else:
                opts = [
                    q.get(k) for k in ("option_a", "option_b", "option_c", "option_d", "A", "B", "C", "D")
                    if q.get(k) is not None
                ]

            ans = q.get("answer_index", q.get(
                "answer", q.get("correct_answer", 0)))
            if isinstance(ans, str):
                letter_map = {"A": 0, "B": 1, "C": 2, "D": 3}
                ans = letter_map.get(ans.strip().upper(), 0)

            normalized_mcqs.append({
                "question": str(q.get("question", "")),
                "options": [str(o) for o in opts[:4]],
                "answer_index": int(ans) if isinstance(ans, int) and 0 <= ans <= 3 else 0,
                "explanation": str(q.get("explanation", "Refer to the study notes above."))
            })

        mcqs = normalized_mcqs

        if len(summary) == 0 or len(mcqs) == 0:
            raise ValueError('Incomplete JSON returned by AI')
    except Exception as e:
        raise HTTPException(
            status_code=502, detail=f"AI service not working: {str(e)}")

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        _ = cursor.execute(
            """ 
            INSERT INTO documents (filename, topic_title, summary_json, mcqs_json)
            VALUES (?,?,?,?)
            """,
            (filename, topic_title, json.dumps(summary), json.dumps(mcqs))
        )
        record_id = cursor.lastrowid
        conn.commit()

        return {
            'id': record_id,
            "filename": filename,
            'topic_title': topic_title,
            'summary': summary,
            'mcqs': mcqs
        }


@app.post('/api/save-score')
async def save_score(payload: ScorePayload):
    if payload.score < 0 or payload.score > 5:
        raise HTTPException(
            status_code=400, detail="Score must be between 0 and 5.")

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        _ = cursor.execute(
            "UPDATE documents SET score = ? WHERE id = ? ",
            (payload.score, payload.id)
        )
        if cursor.rowcount == 0:
            raise HTTPException(
                status_code=404, detail="Document record not found.")
        conn.commit()

    return {'status': 'Saved', 'id': payload.id, 'score': payload.score}


@app.get('/api/history')
async def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        rows = cursor.execute(
            "SELECT id, filename, topic_title, score, created_at FROM documents ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]
