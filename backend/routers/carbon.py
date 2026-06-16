from fastapi import APIRouter, HTTPException
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.carbon import UserProfile, CarbonScore
from services.carbon_calculator import calculate_footprint
from data.emission_factors import BENCHMARKS

router = APIRouter()


@router.post("/calculate", response_model=CarbonScore)
async def calculate_carbon(profile: UserProfile):
    try:
        return calculate_footprint(profile)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/benchmarks")
async def get_benchmarks():
    return BENCHMARKS
