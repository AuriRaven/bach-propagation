from contextlib import asynccontextmanager
import os  # Added to handle environment variables dynamically

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from routers.corpus     import corpus_router
from routers.ai_chat    import ai_router
from routers.analysis   import analysis_router
from routers.generation import generation_router, load_generator

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan — load the music generator once at startup.
    NOTE: on Vercel (serverless) this runs on every cold start. If the model
    grows heavy, consider loading it lazily instead.
    """
    try:
        await load_generator()
    except Exception as e:
        print(f"Error loading the generator: {e}")
    yield

app = FastAPI(
    title="Motif AI - Bach Propagation",
    lifespan=lifespan,
)

# --- CORS ---
# Read the production URL from an environment variable, defaulting to localhost
frontend_url = os.getenv("FRONTEND_URL", "http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    # Allow both localhost and the production URL (use "*" for throwaway testing)
    allow_origins=[frontend_url, "http://localhost:3000"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(corpus_router,     prefix="/api")
app.include_router(ai_router,         prefix="/api")
app.include_router(analysis_router,   prefix="/api")
app.include_router(generation_router, prefix="/api")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/")
def read_root():
    # Handy for confirming a successful deploy straight from the browser
    return {
        "status": "online",
        "project": "Bach Propagation",
        "docs": "/docs"
    }