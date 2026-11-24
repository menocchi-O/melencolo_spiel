
import httpx

from backend.config import SUPABASE_URL, SUPABASE_KEY
from backend.database.client import supabase

print("Testing Supabase connection...")

try:
    response = httpx.get(
        f"{SUPABASE_URL}/auth/v1/health",
        headers={
            "apikey": SUPABASE_KEY
        },
        timeout=10.0
    )

    print("HTTP status:", response.status_code)

    if response.is_success:
        print("Supabase API is reachable!")
    else:
        print("Supabase returned an unexpected response.")
        print(response.text[:300])

except httpx.RequestError as exc:
    print("Connection failed:", exc)

print("Client object:", type(supabase).__name__)
