from fastapi import APIRouter

router = APIRouter()


@router.get("/leaderboard")
async def leaderboard():
    return {
        "users": [
            {"rank": 1, "name": "Sarah K.", "city": "Amsterdam", "score": 1.8, "grade": "A", "reduction": 45},
            {"rank": 2, "name": "Tom R.", "city": "Copenhagen", "score": 2.1, "grade": "A", "reduction": 38},
            {"rank": 3, "name": "Maya L.", "city": "Portland", "score": 2.4, "grade": "A", "reduction": 35},
            {"rank": 4, "name": "Alex B.", "city": "Berlin", "score": 2.8, "grade": "A", "reduction": 32},
            {"rank": 5, "name": "Priya S.", "city": "Singapore", "score": 3.1, "grade": "B", "reduction": 28},
            {"rank": 6, "name": "James W.", "city": "London", "score": 3.4, "grade": "B", "reduction": 25},
            {"rank": 7, "name": "Elena M.", "city": "Barcelona", "score": 3.7, "grade": "B", "reduction": 22},
            {"rank": 8, "name": "David C.", "city": "Toronto", "score": 4.0, "grade": "B", "reduction": 18},
            {"rank": 9, "name": "Aiko T.", "city": "Tokyo", "score": 4.2, "grade": "B", "reduction": 15},
            {"rank": 10, "name": "Luis F.", "city": "São Paulo", "score": 4.5, "grade": "B", "reduction": 12},
        ]
    }


@router.get("/challenges")
async def challenges():
    return {
        "challenges": [
            {"id": "1", "title": "30-Day Meatless Challenge", "participants": 1247, "target": 2000, "co2_saved": 3.7, "days_left": 12},
            {"id": "2", "title": "Car-Free Week", "participants": 893, "target": 1000, "co2_saved": 1.2, "days_left": 4},
            {"id": "3", "title": "Zero Waste July", "participants": 2156, "target": 3000, "co2_saved": 5.1, "days_left": 18},
        ]
    }


@router.get("/trending")
async def trending():
    return {
        "actions": [
            {"action": "Switched to plant-based milk", "count": 342, "co2_impact": 0.15},
            {"action": "Started composting", "count": 287, "co2_impact": 0.08},
            {"action": "Installed EV charger", "count": 198, "co2_impact": 2.3},
            {"action": "Signed up for green energy", "count": 445, "co2_impact": 1.1},
            {"action": "Reduced weekly driving by 20%", "count": 521, "co2_impact": 0.4},
        ]
    }
