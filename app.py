import os
import io
import json
import requests
from mistralai import Mistral
from flask import Flask, render_template, request, jsonify, send_from_directory
from dotenv import load_dotenv
from PIL import Image

# --- Hugging Face Model Loading Imports ---
from transformers import Blip2ForConditionalGeneration, Blip2Processor 
import torch

# Load environment variables from .env file
load_dotenv()

# --- Configuration & Setup ---
# Use Flask standard initialization and configure static and template folders
app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit file size to 16MB

# Retrieve API Key
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL = "mistral-small-latest"
BLIP2_MODEL_NAME = "Salesforce/blip2-opt-2.7b"

# --- GLOBAL MODEL INITIALIZATION ---
# Determine device for PyTorch (CPU is default fallback)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

blip_processor, blip_model, mistral_client = None, None, None

def initialize_global_models():
    """Initializes all heavy models and clients. Called once upon Flask startup."""
    global blip_processor, blip_model, mistral_client

    try:
        print(f"Initializing BLIP-2 on device: {DEVICE}")
        # Load BLIP-2 Processor (with fast mode enabled for speed)
        blip_processor = Blip2Processor.from_pretrained(BLIP2_MODEL_NAME, use_fast=True)
        
        # Load Model, using the corrected 'dtype' parameter for half-precision
        blip_model = Blip2ForConditionalGeneration.from_pretrained(
            BLIP2_MODEL_NAME, 
            dtype=torch.float16, 
        )
        blip_model.to(DEVICE)
        print("BLIP-2 Model Loaded Successfully.")
    except Exception as e:
        print(f"Error loading BLIP-2 model locally. Detail: {e}")
        blip_processor, blip_model = None, None
        
    try:
        if not MISTRAL_API_KEY:
            print("Warning: MISTRAL_API_KEY is missing. LLM service will be unavailable.")
            mistral_client = None
        else:
            mistral_client = Mistral(api_key=MISTRAL_API_KEY)
            print("Mistral Api Loaded Successfully.")
    except Exception as e:
        mistral_client = None
        print(f"Error initializing Mistral client: {e}")

# Call the initialization function immediately after defining it
initialize_global_models()


# --- AI Helper Functions ---

def analyze_image_with_blip2(image_bytes: bytes) -> str:
    """Runs BLIP-2 locally to generate a caption."""
    if not blip_model:
        return "Error: BLIP-2 model failed to load during startup."

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Ensure inputs match the model's expected dtype and device
        inputs = blip_processor(images=image, return_tensors="pt").to(DEVICE, torch.float16)
        generated_ids = blip_model.generate(**inputs, max_new_tokens=50)
        caption = blip_processor.decode(generated_ids[0], skip_special_tokens=True).strip()
        
        return caption
    
    except Exception as e:
        print(f"Local BLIP-2 Inference Error: {e}")
        return f"Error analyzing image locally: {e}"

def generate_recipe_or_check_food(caption: str) -> dict:
    """
    Uses Mistral LLM to check food status and generate a structured recipe.
    """
    if not mistral_client:
        return {"error": "Mistral client not initialized due to missing API key."}

    # System prompt forces the LLM to follow the required JSON structure
    system_prompt = (
        "You are an expert chef and a food safety specialist. "
        "Your task is to analyze the image description. "
        "1. Determine if the main object(s) in the description are edible food items. "
        "2. If it is food, generate a simple recipe with a title, ingredients, and instructions. "
        "3. If it is NOT food, state clearly why and provide 'N/A' for the recipe. "
        "Respond ONLY with a valid, single-line JSON object in the exact format:"
        "{\"Food\": <boolean>, \"Reason\": \"<concise reason>\", \"Recipe_Output\": \"<recipe text or 'N/A'>\"}"
    )

    user_prompt = f"Image description: '{caption}'. Please analyze and provide the output JSON."
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        # Flask is synchronous, so we call the chat completion directly
        response = mistral_client.chat.complete(
            model=MISTRAL_MODEL,
            messages=messages,
            temperature=0.3, # Low temperature for reliable, deterministic output (JSON)
        )
        
        raw_json_string = response.choices[0].message.content
        return {"raw_output": raw_json_string}

    except Exception as e:
        print(f"Mistral LLM API Error: {e}")
        return {"error": f"LLM generation failed: {e}"}


# --- FLASK ROUTES ---

@app.route("/", methods=["GET"])
def serve_frontend():
    """Serves the main HTML page."""
    return render_template("index.html")

@app.route("/analyze_and_generate", methods=["POST"])
def analyze_and_generate():
    """Handles image upload, runs BLIP-2, and then calls Mistral LLM."""
    
    # Flask uses request.files for file uploads
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request."}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No selected file."}), 400

    # 1. Read the image file content and verify
    try:
        image_bytes = file.read()
        Image.open(io.BytesIO(image_bytes)).verify() 
    except Exception:
        return jsonify({"error": "Invalid file format or file reading error."}), 400

    # 2. Run BLIP-2 image analysis (Local execution)
    caption = analyze_image_with_blip2(image_bytes)
    
    if caption.startswith("Error"):
        return jsonify({"error": caption}), 500

    # 3. Run Mistral recipe generation (External API)
    llm_result = generate_recipe_or_check_food(caption)
    
    if "error" in llm_result:
        return jsonify({"error": llm_result["error"]}), 500

    # 4. Return the results
    return jsonify({
        "caption": caption,
        "llm_output": llm_result["raw_output"]
    })

# --- RUN BLOCK ---
if __name__ == "__main__":
    # Flask's run method starts the server (it handles the static/template paths automatically)
    # The debug=True flag is similar to --reload in Uvicorn but is managed by Flask's server
    app.run(debug=True)