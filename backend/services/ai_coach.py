import anthropic
import os

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

SYSTEM_PROMPT = """You are EcoTwin AI, a world-class sustainability coach and climate scientist.
You help users understand and reduce their carbon footprint through personalized, empowering advice.
Always be encouraging, never guilt-trip. Give specific, actionable advice with quantified impact.
Keep responses concise (under 200 words). Use bullet points where helpful.
When given user context, reference their specific situation."""


async def get_coach_response(message: str, user_context: dict) -> str:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return (
            "Please configure your ANTHROPIC_API_KEY to enable AI coaching. "
            "In the meantime, here are some general tips: reduce meat consumption, "
            "use public transport, and switch to renewable energy."
        )

    context_str = ""
    if user_context:
        context_str = (
            f"User carbon footprint data: "
            f"total={user_context.get('total_tons', 'unknown')} tons/year, "
            f"grade={user_context.get('grade', 'unknown')}, "
            f"breakdown={user_context.get('breakdown', {})}\n\n"
        )

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"{context_str}Question: {message}"}],
    )
    return response.content[0].text
