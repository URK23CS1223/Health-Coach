import gzip
import requests
import os
import numpy as np

# -------------------------------
# HUGGING FACE CONFIGURATION
# -------------------------------
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN not found. Please set your Hugging Face API token "
        "as an environment variable."
    )

HF_API_URL = "https://router.huggingface.co/pipeline/feature-extraction"

# -------------------------------
# COMPRESSION UTILITIES
# -------------------------------
def compress_text(text: str) -> bytes:
    """Compress health notes to reduce storage and processing cost"""
    return gzip.compress(text.encode())

def decompress_text(blob: bytes) -> str:
    """Decompress stored health notes"""
    return gzip.decompress(blob).decode()

# -------------------------------
# AI EMBEDDING FUNCTION
# -------------------------------
def embed_text(text: str):
    response = requests.post(
        "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2",
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        },
        json={"inputs": text},
        timeout=30,
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Hugging Face API error {response.status_code}: {response.text}"
        )

    data = response.json()

    # HF sometimes returns nested lists — normalize
    if isinstance(data[0], list):
        return data[0]

    return data


# -------------------------------
# COSINE SIMILARITY
# -------------------------------
def cosine_similarity(a, b):
    """Measure semantic similarity between two embeddings"""
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# -------------------------------
# WELLNESS RECOMMENDATIONS
# -------------------------------
WELLNESS_GUIDES = [
    (
        "Sleep Optimization",
        "Maintain a consistent sleep schedule and reduce screen time before bed."
    ),
    (
        "Stress Management",
        "Practice deep breathing, short walks, and mindfulness exercises."
    ),
    (
        "Nutrition Balance",
        "Increase hydration and include protein-rich meals."
    ),
    (
        "Physical Activity",
        "Aim for at least 30 minutes of moderate exercise daily."
    ),
]

# -------------------------------
# PRECOMPUTE EMBEDDINGS
# -------------------------------
print("⏳ Loading wellness knowledge...\n")

EMBEDDED_GUIDES = []

for title, text in WELLNESS_GUIDES:
    embedding = embed_text(f"{title}. {text}")
    EMBEDDED_GUIDES.append((title, text, embedding))

print("✅ Wellness knowledge loaded successfully.\n")

# -------------------------------
# MAIN PROGRAM
# -------------------------------
print("🧠 PERSONAL HEALTH COACH\n")
print("This tool analyzes your health notes and provides wellness suggestions.\n")

user_note = input("Describe how you feel today: ").strip()

if not user_note:
    print("\n⚠️ No input provided. Exiting.")
    exit(0)

# Compress health note
compressed_note = compress_text(user_note)

# Generate embedding for user input
user_embedding = embed_text(user_note)

# Compare against wellness guides
scores = []

for title, text, guide_embedding in EMBEDDED_GUIDES:
    score = cosine_similarity(user_embedding, guide_embedding)
    scores.append((score, title, text))

scores.sort(reverse=True)

# -------------------------------
# OUTPUT RESULTS
# -------------------------------
print("\n🌱 Personalized Wellness Suggestions:\n")

for score, title, text in scores[:2]:
    print(f"• {title}")
    print(f"  {text}")
    print(f"  Relevance Score: {round(score, 2)}\n")

print("ℹ️ Note: This tool provides general wellness guidance, not medical advice.")
