from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from .routers import auth, dashboard, url_scanner, image_scanner, history, profile
from .database import Base, engine

app = FastAPI(title="PHISHGUARD AI", version="1.0.0")

@app.on_event("startup")
def create_database_tables():
    Base.metadata.create_all(bind=engine)

# CORS settings - allow frontend origin (adjust as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(dashboard.router, prefix="/api/dashboard", tags=["dashboard"])
app.include_router(url_scanner.router, prefix="/api/scan/url", tags=["url_scanner"])
app.include_router(image_scanner.router, prefix="/api/scan/image", tags=["image_scanner"])
app.include_router(history.router, prefix="/api/history", tags=["history"])
app.include_router(profile.router, prefix="/api/profile", tags=["profile"])

@app.get("/health")
async def health_check():
    return {"status": "ok"}

frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
