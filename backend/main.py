from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from routers import carbon, simulator, coach, roadmap, community

app = FastAPI(
    title="EcoTwin API",
    version="1.0.0",
    description="AI-powered carbon footprint platform",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(carbon.router, prefix="/api/carbon", tags=["carbon"])
app.include_router(simulator.router, prefix="/api/simulator", tags=["simulator"])
app.include_router(coach.router, prefix="/api/coach", tags=["coach"])
app.include_router(roadmap.router, prefix="/api/roadmap", tags=["roadmap"])
app.include_router(community.router, prefix="/api/community", tags=["community"])


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
