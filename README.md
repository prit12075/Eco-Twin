# EcoTwin AI - Carbon Footprint Intelligence Platform

EcoTwin is an AI-powered platform that helps individuals understand, simulate, and reduce their personal carbon footprint. It combines precise emissions calculations with Claude-powered coaching and community features to make sustainability actionable.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        EcoTwin Platform                         │
│                                                                 │
│  ┌───────────────────┐         ┌───────────────────────────┐   │
│  │   Frontend (React) │◄───────►│   FastAPI Backend          │   │
│  │   localhost:3000   │  HTTP   │   localhost:8000           │   │
│  └───────────────────┘         └───────────┬───────────────┘   │
│                                             │                   │
│                          ┌──────────────────┼──────────────┐   │
│                          │                  │              │   │
│                    ┌─────▼──────┐   ┌───────▼──────┐      │   │
│                    │  Emission   │   │  Anthropic   │      │   │
│                    │  Factors   │   │  Claude API  │      │   │
│                    │  (Local)   │   │  (ai_coach)  │      │   │
│                    └────────────┘   └──────────────┘      │   │
│                                                            │   │
│  API Routes:                                               │   │
│  /api/carbon      - Footprint calculation                  │   │
│  /api/simulator   - What-if scenario modeling              │   │
│  /api/coach       - Claude AI coaching chat                │   │
│  /api/roadmap     - Personalized action plan               │   │
│  /api/community   - Leaderboards, challenges, trends       │   │
└─────────────────────────────────────────────────────────────────┘
```

## Features

- **Carbon Footprint Calculator** - Calculates annual CO2e emissions across transport, food, energy, shopping, and travel categories using validated emission factors
- **Impact Simulator** - Models the effect of lifestyle changes (switching to EV, going vegetarian, installing solar, etc.) with monetary savings and tree equivalents
- **AI Sustainability Coach** - Claude-powered chat coach that gives personalized, quantified advice based on your actual footprint data
- **Personalized Roadmap** - 12-step action plan ordered by difficulty and impact, from LED bulbs to solar panels
- **Community Hub** - Leaderboard of low-carbon users, active group challenges, and trending actions

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, Uvicorn
- **AI**: Anthropic Claude (claude-sonnet-4-6)
- **Validation**: Pydantic v2
- **HTTP Client**: HTTPX

## Project Structure

```
Eco-Twin/
├── README.md
└── backend/
    ├── main.py                    # FastAPI app entry point
    ├── requirements.txt
    ├── data/
    │   └── emission_factors.py    # CO2 emission constants and benchmarks
    ├── models/
    │   ├── carbon.py              # Pydantic models for all carbon data
    │   └── user.py                # User model
    ├── services/
    │   ├── carbon_calculator.py   # Core footprint calculation engine
    │   ├── impact_simulator.py    # Scenario simulation logic
    │   └── ai_coach.py            # Claude API integration
    └── routers/
        ├── carbon.py              # /api/carbon routes
        ├── simulator.py           # /api/simulator routes
        ├── coach.py               # /api/coach routes
        ├── roadmap.py             # /api/roadmap routes
        └── community.py           # /api/community routes
```

## Setup Instructions

### Prerequisites

- Python 3.11 or higher
- An Anthropic API key (get one at https://console.anthropic.com)

### Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd Eco-Twin
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

4. Set your Anthropic API key:
   ```bash
   export ANTHROPIC_API_KEY=sk-ant-...
   ```
   Or create a `.env` file in `backend/`:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

5. Start the backend server:
   ```bash
   python main.py
   ```
   The API will be available at `http://localhost:8000`.

6. View the interactive API docs at `http://localhost:8000/docs`.

## API Reference

### POST /api/carbon/calculate
Calculate a user's annual carbon footprint.

**Request body**: `UserProfile` JSON object with transport, food, energy, shopping, and travel sub-objects.

**Response**: Total tons CO2e, breakdown by category, letter grade (A-F), global benchmarks, and percentile ranking.

### POST /api/simulator/simulate
Model the impact of one or more lifestyle changes.

**Request body**: `{ "profile": UserProfile, "changes": { "buy_ev": true, "vegetarian_diet": true, ... } }`

**Available change keys**: `vegetarian_diet`, `buy_ev`, `install_solar`, `public_transport_3x`, `reduce_flights_50`, `led_bulbs`, `reduce_fast_fashion`

**Response**: Original vs new footprint, savings in tons and money, tree equivalent, percentage reduction.

### POST /api/coach/chat
Get AI coaching advice from Claude.

**Request body**: `{ "message": "How can I reduce my transport emissions?", "user_context": { "total_tons": 8.5, "grade": "C", "breakdown": {...} } }`

**Response**: `{ "response": "<coaching text>" }`

### POST /api/roadmap/generate
Generate a personalized 12-step sustainability action plan.

**Request body**: `UserProfile`

**Response**: List of `RoadmapMilestone` objects with difficulty, cost range, CO2 reduction, and timeline.

### GET /api/community/leaderboard
Top 10 users by lowest carbon footprint.

### GET /api/community/challenges
Active group sustainability challenges with participant counts.

### GET /api/community/trending
Trending sustainability actions with community adoption counts.

### GET /health
Health check endpoint. Returns `{ "status": "ok", "version": "1.0.0" }`.

## Emission Factors

Emission factors are sourced from UK BEIS, IPCC AR6, and peer-reviewed lifecycle analyses:

| Category | Factor | Unit |
|---|---|---|
| Petrol car | 0.192 | kg CO2e/km |
| Diesel car | 0.171 | kg CO2e/km |
| Electric car | 0.053 | kg CO2e/km |
| Bus | 0.089 | kg CO2e/km |
| Train | 0.041 | kg CO2e/km |
| Vegan diet | 1.5 | tons CO2e/year |
| Vegetarian diet | 1.7 | tons CO2e/year |
| Omnivore diet | 2.5 | tons CO2e/year |
| Heavy meat diet | 3.3 | tons CO2e/year |
| Renewable electricity | 0.020 | kg CO2e/kWh |
| Mixed grid electricity | 0.233 | kg CO2e/kWh |
| Fossil electricity | 0.450 | kg CO2e/kWh |
| Short-haul flight | 0.255 | tons CO2e/flight |
| Long-haul flight | 1.620 | tons CO2e/flight |

## Grading Scale

| Grade | Annual CO2e |
|---|---|
| A | <= 3 tons |
| B | 3-6 tons |
| C | 6-10 tons |
| D | 10-15 tons |
| F | > 15 tons |

The 2030 climate target is 2.5 tons per person per year.
