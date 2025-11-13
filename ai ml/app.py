from flask import Flask, request, jsonify, render_template
import requests
import csv
import os
import torch
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

# Public API endpoint (from the challenge)
MESSAGES_API = "https://november7-730026606190.europe-west1.run.app/messages"

# Local CSV file to store question-answer history
DATA_FILE = "data/qa_history.csv"
os.makedirs("data", exist_ok=True)

# Load small sentence-transformer model once for semantic similarity
model = SentenceTransformer('all-MiniLM-L6-v2')

@app.route("/")
def home():
    """Render main page."""
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    """Handle question input and return best matching message."""
    # Get the user’s question from form or JSON
    question = request.form.get("question") or request.json.get("question")
    if not question:
        return jsonify({"error": "No question provided"}), 400
    question = question.strip()

    # Fetch member messages from the provided API
    try:
        response = requests.get(MESSAGES_API + "?skip=0&limit=100")
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        return jsonify({"error": f"Failed to fetch data: {e}"}), 500

    # Extract message data
    messages = data.get("items", [])
    if not messages:
        return jsonify({"answer": "No member messages found."})

    texts = [m.get("message", "") for m in messages]
    names = [m.get("user_name", "Unknown") for m in messages]
    ids = [m.get("id", "") for m in messages]

    # Encode question and all messages for semantic similarity
    q_emb = model.encode(question, convert_to_tensor=True)
    msg_embs = model.encode(texts, convert_to_tensor=True)

    # Compute cosine similarity between question and each message
    similarities = util.cos_sim(q_emb, msg_embs)[0]
    top_indices = torch.topk(similarities, 5).indices.tolist()

    # Gather results (semantic top matches)
    results = []
    for idx in top_indices:
        score = similarities[idx].item()
        if score < 0.35:  # threshold for semantic confidence
            continue
        results.append({
            "name": names[idx],
            "message": texts[idx],
            "id": ids[idx],
            "confidence": round(score, 2)
        })

    #  Fallback: If no semantic results found, use keyword match
    if not results:
        q_lower = question.lower()
        for msg, name, mid in zip(texts, names, ids):
            if (
                q_lower in msg.lower()
                or q_lower in name.lower()
                or q_lower in mid.lower()
            ):
                results.append({
                    "name": name,
                    "message": msg,
                    "id": mid,
                    "confidence": 1.0
                })

    # Choose the best match
    if not results:
        answer = "Sorry, I couldn’t find any relevant information."
    else:
        best = results[0]
        answer = f"{best['name']}: {best['message']}"

    # Save Q&A history to CSV
    with open(DATA_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([question, answer])

    print(f"[DEBUG] Answer: {answer}")
    return jsonify({"answer": answer, "top_results": results})


@app.route("/history")
def history():
    """Display stored Q&A pairs in a simple HTML table."""
    history_data = []
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            history_data = list(reader)
    return render_template("history.html", history=history_data)


if __name__ == "__main__":
    app.run(debug=True)
