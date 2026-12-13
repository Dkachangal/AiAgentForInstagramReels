import json
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

# Hardcode your values here before running locally
CLIENT_ID = ""
CLIENT_SECRET = ""
REFRESH_TOKEN = ""

TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

creds = Credentials(
    token=None,
    refresh_token=REFRESH_TOKEN,
    token_uri=TOKEN_URI,
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    scopes=SCOPES,
)

# Force a token refresh from Google OAuth servers
creds.refresh(Request())

token_data = {
    "token": creds.token,
    "refresh_token": creds.refresh_token,
    "token_uri": creds.token_uri,
    "client_id": creds.client_id,
    "client_secret": creds.client_secret,
    "scopes": list(creds.scopes or SCOPES),
    "expiry": creds.expiry.isoformat() + "Z" if creds.expiry else None,
}

with open("token.json", "w", encoding="utf-8") as f:
    json.dump(token_data, f, indent=2)

print("Saved fresh token.json successfully.")