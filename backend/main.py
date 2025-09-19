import os, uuid, json, shutil
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, ForeignKey
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
import PyPDF2
import requests
from huggingface_hub import InferenceClient

# --- Load environment variables ---
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL = os.getenv("HF_MODEL", "google/flan-t5-small")

if not HF_API_KEY:
    print("Warning: HF_API_KEY not set.")

# ✅ Use only InferenceClient (new API)
hf_inference = InferenceClient(model=HF_MODEL, token=HF_API_KEY)


# --- Database setup ---
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "jobs.db")
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class Job(Base):
    __tablename__ = "jobs"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200))
    company = Column(String(200))
    location = Column(String(200))
    description = Column(Text)
    skills = Column(Text, default="[]")

class Candidate(Base):
    __tablename__ = "candidates"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200))
    email = Column(String(200))
    resume_text = Column(Text)
    resume_path = Column(String(500))
    skills = Column(Text, default="[]")

class Match(Base):
    __tablename__ = "matches"
    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id"))
    job_id = Column(Integer, ForeignKey("jobs.id"))
    match_score = Column(Float)
    matched_skills = Column(Text)
    missing_skills = Column(Text)
    explanation = Column(Text)

Base.metadata.create_all(bind=engine)

# --- FastAPI app ---
app = FastAPI(title="Job Portal with HuggingFace LLM")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

def extract_text_from_pdf(path: str) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            t = page.extract_text()
            if t: text.append(t)
    return "\n".join(text)

def seed_jobs():
    db = SessionLocal()
    if db.query(Job).count() == 0:
        resp = requests.get("https://jsonplaceholder.typicode.com/posts")
        data = resp.json()[:10]
        for i, item in enumerate(data):
            job = Job(
                title=item["title"][:80],
                company=f"Company {i+1}",
                location="Remote",
                description=item["body"],
                skills="[]",
            )
            db.add(job)
        db.commit()
    db.close()
seed_jobs()

def hf_generate(prompt: str, max_new_tokens=200):
    try:
        # Send the text prompt to Hugging Face model
        out = hf_inference.text_generation(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.2,  # lower = more focused, higher = more creative
        )
        return out
    except Exception as e:
        print("HF generate error:", e)
        return ""


def call_llm_extract_skills(text: str) -> List[str]:
    prompt = (
        "Extract skills from the following text. "
        "Return ONLY valid JSON like {\"skills\": [\"python\", \"sql\"]}.\n\n"
        f"Text:\n{text[:2000]}"
    )
    raw = hf_generate(prompt, 256)
    try:
        start, end = raw.find("{"), raw.rfind("}")+1
        parsed = json.loads(raw[start:end])
        skills = [s.strip().lower() for s in parsed.get("skills", [])]
        return sorted(set(skills))
    except Exception:
        return []

def call_llm_explain_match(job_title, candidate_name, matched, missing, score):
    prompt = (
        f"Explain briefly (2-3 sentences) why candidate {candidate_name} "
        f"matches or not matches the job {job_title}.\n"
        f"Matched: {matched}\nMissing: {missing}\nScore: {score:.1f}%"
    )
    return hf_generate(prompt, 120).strip()

@app.get("/api/jobs")
def list_jobs(search: Optional[str] = None):
    db = SessionLocal()
    q = db.query(Job)
    if search:
        q = q.filter(Job.title.ilike(f"%{search}%"))
    jobs = q.all()
    out = [{"id":j.id,"title":j.title,"company":j.company,
            "location":j.location,"description":j.description,
            "skills":json.loads(j.skills)} for j in jobs]
    db.close()
    return out

@app.post("/api/upload_resume")
def upload_resume(name: str = Form(...), email: str = Form(...), file: UploadFile = File(...)):
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, "wb") as f: shutil.copyfileobj(file.file, f)
    text = extract_text_from_pdf(path)
    db = SessionLocal()
    cand = Candidate(name=name,email=email,resume_text=text,resume_path=path,skills="[]")
    db.add(cand); db.commit(); db.refresh(cand)
    db.close()
    return {"candidate_id": cand.id}

@app.post("/api/recommendations/{candidate_id}")
def recommendations(candidate_id: int):
    db = SessionLocal()
    cand = db.query(Candidate).filter_by(id=candidate_id).first()
    if not cand: raise HTTPException(404, "Candidate not found")
    cand_skills = json.loads(cand.skills)
    if not cand_skills:
        cand_skills = call_llm_extract_skills(cand.resume_text)
        cand.skills = json.dumps(cand_skills)
        db.commit()
    results = []
    for job in db.query(Job).all():
        job_skills = json.loads(job.skills)
        if not job_skills:
            job_skills = call_llm_extract_skills(job.description)
            job.skills = json.dumps(job_skills)
            db.commit()
        set_job, set_cand = set(job_skills), set(cand_skills)
        matched, missing = list(set_job & set_cand), list(set_job - set_cand)
        score = (len(matched)/len(set_job)*100) if set_job else 0
        explanation = call_llm_explain_match(job.title, cand.name, matched, missing, score)
        results.append({"job":job.title,"company":job.company,"score":round(score,1),
                        "matched":matched,"missing":missing,"explanation":explanation})
    db.close()
    results.sort(key=lambda r: r["score"], reverse=True)
    return {"matches": results[:5]}
