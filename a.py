from google_auth_oauthlib.flow import InstalledAppFlow

# Hardcode your Google OAuth Desktop/Web client credentials here
CLIENT_ID = ""
CLIENT_SECRET = ""

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

client_config = {
    "installed": {
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost"],
    }
}

flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

with open("token.json", "w", encoding="utf-8") as f:
    f.write(creds.to_json())

print("Has refresh_token:", bool(creds.refresh_token))
print("Saved token.json successfully.")