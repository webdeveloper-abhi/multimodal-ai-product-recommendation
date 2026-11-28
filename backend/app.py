
# ============================================================
# MULTIMODAL AI PRODUCT RECOMMENDATION SYSTEM
# Flask Backend Application
# ============================================================

import sys
import uuid
from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python import path
sys.path.insert(0, str(PROJECT_ROOT))

# ------------------------------------------------------------
# 2. IMPORTS
# ------------------------------------------------------------

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

from backend.services.recommendation_service import (
    RecommendationService
)

# ------------------------------------------------------------
# 3. APPLICATION CONFIGURATION
# ------------------------------------------------------------

IMAGE_DIR = PROJECT_ROOT / "data/raw/fashion/images"

EMBEDDING_FILE = (
    PROJECT_ROOT / "data/processed/product_embeddings.npz"
)

UPLOAD_DIR = PROJECT_ROOT / "backend/uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app = Flask(__name__)

CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# ------------------------------------------------------------
# 4. INITIALIZE RECOMMENDATION ENGINE
# ------------------------------------------------------------

print("\nInitializing recommendation engine...")

recommender = RecommendationService()

recommender.initialize(EMBEDDING_FILE)

print("API recommendation engine ready!\n")

# ------------------------------------------------------------
# 5. HELPER FUNCTIONS
# ------------------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ------------------------------------------------------------
# 6. HOME ROUTE
# ------------------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "AI Product Recommendation API is running!",
        "status": "success"
    })


# ------------------------------------------------------------
# 7. HEALTH CHECK ROUTE
# ------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "application": "Multimodal AI Product Recommendation System",
        "recommendation_engine": recommender.is_initialized,
        "indexed_products": recommender.vector_search.index.ntotal
    })


# ------------------------------------------------------------
# 8. PRODUCT RECOMMENDATION API
# ------------------------------------------------------------

@app.route("/api/recommend", methods=["POST"])
def recommend_products():

    saved_image_path = None

    try:

        # -----------------------------------------------
        # Read request parameters
        # -----------------------------------------------

        caption = request.form.get(
            "caption", ""
        ).strip()

        category = request.form.get("category") or None

        color = request.form.get("color") or None

        article_type = (
            request.form.get("article_type") or None
        )

        top_k = int(request.form.get("top_k", 5))

        image_weight = float(
            request.form.get("image_weight", 0.7)
        )

        text_weight = float(
            request.form.get("text_weight", 0.3)
        )

        uploaded_file = request.files.get("image")

        # -----------------------------------------------
        # Validate input
        # -----------------------------------------------

        has_image = (
            uploaded_file is not None
            and uploaded_file.filename != ""
        )

        if not caption and not has_image:

            return jsonify({
                "error": "Please provide an image or caption."
            }), 400

        if top_k < 1 or top_k > 50:

            return jsonify({
                "error": "top_k must be between 1 and 50."
            }), 400

        if image_weight < 0 or text_weight < 0:

            return jsonify({
                "error": "Weights cannot be negative."
            }), 400

        if image_weight + text_weight == 0:

            return jsonify({
                "error": "At least one weight must be positive."
            }), 400

        # -----------------------------------------------
        # Save uploaded image temporarily
        # -----------------------------------------------

        if has_image:

            if not allowed_file(uploaded_file.filename):

                return jsonify({
                    "error": "Only JPG, JPEG and PNG images are allowed."
                }), 400

            safe_name = secure_filename(
                uploaded_file.filename
            )

            extension = safe_name.rsplit(".", 1)[1].lower()

            unique_name = f"{uuid.uuid4().hex}.{extension}"

            saved_image_path = UPLOAD_DIR / unique_name

            uploaded_file.save(saved_image_path)

        # -----------------------------------------------
        # Generate recommendations
        # -----------------------------------------------

        results = recommender.recommend(

            image_path=saved_image_path,

            caption=caption or None,

            top_k=top_k,

            category=category,

            color=color,

            article_type=article_type,

            image_weight=image_weight,

            text_weight=text_weight
        )

        # -----------------------------------------------
        # Prepare JSON response
        # -----------------------------------------------

        products = []

        for product in results:

            products.append({

                "id": product["id"],

                "name": product["name"],

                "category": product["category"],

                "subcategory": product["subcategory"],

                "article_type": product["article_type"],

                "color": product["color"],

                "gender": product["gender"],

                "similarity": round(
                    product["similarity"], 4
                ),

                "image_url": (
                    f"/api/products/{product['id']}/image"
                )

            })

        return jsonify({

            "status": "success",

            "total_results": len(products),

            "recommendations": products

        }), 200

    # ----------------------------------------------------
    # ERROR HANDLING
    # ----------------------------------------------------

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception:

        app.logger.exception(
            "Recommendation request failed"
        )

        return jsonify({
            "error": "Recommendation failed. Check backend logs."
        }), 500

    finally:

        # Delete temporary uploaded image
        if (
            saved_image_path is not None
            and saved_image_path.exists()
        ):

            saved_image_path.unlink()


# ------------------------------------------------------------
# 9. PRODUCT IMAGE API
# ------------------------------------------------------------

@app.route(
    "/api/products/<product_id>/image",
    methods=["GET"]
)
def get_product_image(product_id):

    if not product_id.isdigit():

        return jsonify({
            "error": "Invalid product ID."
        }), 400

    image_path = IMAGE_DIR / f"{product_id}.jpg"

    if not image_path.exists():

        return jsonify({
            "error": "Product image not found."
        }), 404

    return send_file(
        image_path,
        mimetype="image/jpeg"
    )


# ------------------------------------------------------------
# 10. FILE SIZE ERROR HANDLER
# ------------------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Uploaded image exceeds the 10 MB limit."
    }), 413


# ------------------------------------------------------------
# 11. RUN FLASK APPLICATION
# ------------------------------------------------------------

if __name__ == "__main__":

    print("Starting Flask server...")

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True,

        use_reloader=False

    )
