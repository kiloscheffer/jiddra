import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request

import cipher
import common
import lang

app = Flask(__name__, static_folder="static", static_url_path="/")

# Pre-load transitions and language metadata at startup
_transitions = {}
_languages = []
for code in lang.available_languages():
    lang.set_lang(code)
    try:
        _transitions[code] = {
            "bigram": common.load_bigram_transitions(),
            "trigram": common.load_trigram_transitions(),
        }
        _languages.append({"code": code, "name": lang.config().get("name", code)})
    except FileNotFoundError:
        pass

if not _transitions:
    print("WARNING: No languages have built data. Run the data pipeline first.")
    print(
        "  uv run python build_wordlist.py --lang <code> && uv run python build_markov.py --lang <code>"
    )


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/languages")
def languages():
    return jsonify(_languages)


@app.route("/api/cipher", methods=["POST"])
def cipher_endpoint():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "missing text"}), 400

    text = data["text"]
    code = data.get("lang", "en")
    mode = data.get("mode", "encrypt")

    if code not in _transitions:
        return jsonify({"error": f"unknown language: {code}"}), 400
    if mode not in ("encrypt", "decrypt"):
        return jsonify({"error": f"invalid mode: {mode}"}), 400

    lang.set_lang(code)
    t = _transitions[code]

    if mode == "decrypt":
        result = cipher.decrypt_text(text, t["bigram"], t["trigram"])
    else:
        result = cipher.encrypt_text(text, t["bigram"], t["trigram"])

    return jsonify({"result": result})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
