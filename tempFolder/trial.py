import asyncio
import re
import edge_tts

VOICE = "en-AU-WilliamMultilingualNeural"
RATE = "+5%"      # Tweak to taste (e.g., "+0%", "-5%", "-10%")
# PITCH = "-Hz"    # Optional slight depth for space vibes (use "+0Hz" for default)


# Add any English words William mispronounces alongside Hindi text
PRONUNCIATION_FIXES = {
    "Venus": "Veenus",
    "Uranus": "Yoor-uh-nus",
    "Proxima": "Prok-sima",
    "Europa": "Yoo-ropa",
    "NASA": "Naasa",
}

def fix_pronunciation(text: str) -> str:
    for word, phonetic in PRONUNCIATION_FIXES.items():
        # Replaces exact word matches while keeping punctuation intact
        text = re.sub(rf"\b{re.escape(word)}\b", phonetic, text, flags=re.IGNORECASE)
    return text

RAW_SCRIPT = (
    "वैज्ञानिकों ने Venus के घने बादलों में एक ऐसा रहस्य खोजा है... "
    "जो NASA के भी होश उड़ा सकता है।"
)

async def generate_voice():
    clean_script = fix_pronunciation(RAW_SCRIPT)
    communicate = edge_tts.Communicate(clean_script, VOICE, rate=RATE)
    await communicate.save("william_space_short.mp3")
    print(f"Processed text: {clean_script}")
    print("Saved: william_space_short.mp3")

asyncio.run(generate_voice())
