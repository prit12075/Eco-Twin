from fastapi import APIRouter
from pydantic import BaseModel
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.carbon import UserProfile, RoadmapMilestone
from typing import List

router = APIRouter()


def generate_roadmap(profile: UserProfile) -> List[RoadmapMilestone]:
    milestones = [
        RoadmapMilestone(
            id="1",
            title="Switch to LED lighting",
            description="Replace all bulbs with LEDs to cut lighting energy by 75%",
            difficulty="Easy",
            cost_range="$20-50",
            co2_reduction=0.15,
            timeline_days=7,
            category="energy",
        ),
        RoadmapMilestone(
            id="2",
            title="Meatless Mondays",
            description="Cut meat one day/week, reducing food emissions by ~14%",
            difficulty="Easy",
            cost_range="$0",
            co2_reduction=0.3,
            timeline_days=14,
            category="food",
        ),
        RoadmapMilestone(
            id="3",
            title="Public transport trial",
            description="Use public transit for commute 2-3 times/week for a month",
            difficulty="Medium",
            cost_range="$0-30",
            co2_reduction=0.5,
            timeline_days=30,
            category="transport",
        ),
        RoadmapMilestone(
            id="4",
            title="Energy audit",
            description="Get a home energy audit and implement top recommendations",
            difficulty="Medium",
            cost_range="$100-300",
            co2_reduction=0.8,
            timeline_days=45,
            category="energy",
        ),
        RoadmapMilestone(
            id="5",
            title="Reduce food waste",
            description="Meal plan weekly to cut food waste by 50%",
            difficulty="Easy",
            cost_range="$0",
            co2_reduction=0.25,
            timeline_days=30,
            category="food",
        ),
        RoadmapMilestone(
            id="6",
            title="Switch to vegetarian diet",
            description="Transition to a plant-based diet for major footprint reduction",
            difficulty="Medium",
            cost_range="$0",
            co2_reduction=0.8,
            timeline_days=90,
            category="food",
        ),
        RoadmapMilestone(
            id="7",
            title="Install smart thermostat",
            description="Automate heating/cooling for 10-15% energy savings",
            difficulty="Easy",
            cost_range="$150-250",
            co2_reduction=0.3,
            timeline_days=60,
            category="energy",
        ),
        RoadmapMilestone(
            id="8",
            title="Buy an EV or hybrid",
            description="Switch to electric or hybrid vehicle on next purchase",
            difficulty="Hard",
            cost_range="$5000+",
            co2_reduction=2.5,
            timeline_days=365,
            category="transport",
        ),
        RoadmapMilestone(
            id="9",
            title="Install solar panels",
            description="Generate your own clean energy with rooftop solar",
            difficulty="Hard",
            cost_range="$8000-20000",
            co2_reduction=2.0,
            timeline_days=365,
            category="energy",
        ),
        RoadmapMilestone(
            id="10",
            title="Reduce air travel",
            description="Replace one flight with train or video call per year",
            difficulty="Medium",
            cost_range="$0",
            co2_reduction=1.6,
            timeline_days=180,
            category="travel",
        ),
        RoadmapMilestone(
            id="11",
            title="Capsule wardrobe",
            description="Commit to buying max 10 new clothing items per year",
            difficulty="Medium",
            cost_range="$0",
            co2_reduction=0.3,
            timeline_days=90,
            category="shopping",
        ),
        RoadmapMilestone(
            id="12",
            title="Green energy tariff",
            description="Switch electricity supplier to 100% renewable energy",
            difficulty="Easy",
            cost_range="$0-20/month",
            co2_reduction=1.2,
            timeline_days=30,
            category="energy",
        ),
    ]
    return milestones


@router.post("/generate")
async def generate(profile: UserProfile):
    milestones = generate_roadmap(profile)
    return {"milestones": [m.dict() for m in milestones]}
