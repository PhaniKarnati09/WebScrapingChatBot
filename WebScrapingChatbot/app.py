#app.py
import threading
import time
import asyncio
import webbrowser
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from src.backend.crawler import crawl_and_extract
from src.backend.indexer import index_to_chroma
from src.backend.responder import ask_groq_bot 
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="src/frontend/static", static_url_path="/static")
CORS(app)

def crawl_site_startup():
    time.sleep(1) 
    url = "https://www.spsoftglobal.com/"
    print(f"🌐 Crawling: {url}")
    results = asyncio.run(crawl_and_extract(url))
    index_to_chroma(results)
    print(f"✅ Indexed {len(results)} pages from {url}")

    print("🌐 Opening browser at http://192.168.5.10:5000")
    webbrowser.open("http://192.168.5.10:5000")

@app.route("/")
def index():
    return send_from_directory("src/frontend", "index.html")

@app.route("/ask", methods=["POST"])
def ask():
    query = request.json.get("query")
    if not query:
        return jsonify({"error": "Query is required"}), 400
    try:
        answer = ask_groq_bot(query, api_key=os.getenv("GROQ_API_KEY")) 
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    threading.Thread(target=crawl_site_startup, daemon=True).start()
    app.run(debug=True, host="192.168.5.10", use_reloader=False, port=5000)
