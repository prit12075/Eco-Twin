from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.carbon import UserProfile, SimulationResult
from services.impact_simulator import simulate_scenario

router = APIRouter()


class SimulateRequest(BaseModel):
    profile: UserProfile
    changes: dict


@router.post("/simulate", response_model=SimulationResult)
async def simulate(request: SimulateRequest):
    try:
        return simulate_scenario(request.profile, request.changes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
