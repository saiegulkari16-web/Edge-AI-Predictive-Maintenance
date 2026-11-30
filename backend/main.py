from fastapi import FastAPI

from backend.api.routes import router


app = FastAPI(
    title="Edge AI Predictive Maintenance API",
    description="Backend API for RUL prediction, safety monitoring, RAG, and AI decision support.",
    version="1.0.0"
)


app.include_router(router)


@app.get("/")
def root():

    return {
        "project": "Edge AI",
        "status": "Backend is running",
        "message": "Predictive maintenance backend API is active"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }