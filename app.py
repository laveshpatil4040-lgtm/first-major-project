from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import pickle
import joblib
import os
import re
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "career_recommendation_secret_key_2026")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

# =========================
# PATH SETUP
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")
MODEL_FALLBACK_PATH = os.path.join(BASE_DIR, "career_model.pkl")
PIPELINE_FALLBACK_PATH = os.path.join(BASE_DIR, "career_pipeline.pkl")

# =========================
# LOAD MODEL + ENCODER
# =========================
model = None
label_encoder = None

def load_serialized(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        # Many sklearn artifacts are stored with joblib despite .pkl extension.
        return joblib.load(path)

try:
    model = load_serialized(MODEL_PATH)
    print("Career model loaded successfully from:", MODEL_PATH)
except Exception as e:
    print("Primary model load failed:", e)

if model is None:
    for fallback_path in [MODEL_FALLBACK_PATH, PIPELINE_FALLBACK_PATH]:
        try:
            if os.path.exists(fallback_path):
                model = load_serialized(fallback_path)
                print("Career model loaded successfully from:", fallback_path)
                break
        except Exception as e:
            print(f"Error loading fallback model at {fallback_path}:", e)

try:
    if os.path.exists(ENCODER_PATH):
        label_encoder = load_serialized(ENCODER_PATH)
        print("Label encoder loaded successfully from:", ENCODER_PATH)
    else:
        print("label_encoder.pkl not found. Prediction will still work if model already returns labels.")
except Exception as e:
    print("Error loading label_encoder.pkl:", e)

# =========================
# DEMO USERS
# =========================
users = {
    "admin": "admin123",
    "student": "student123"
}

# =========================
# HELPER FUNCTIONS
# =========================
def safe_int(value, default=0):
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except:
        return default

def safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except:
        return default

def clamp(value, low, high):
    return max(low, min(high, value))

def sanitize_text(value, default):
    text = str(value).strip() if value is not None else ""
    return text or default

def is_valid_username(username):
    return bool(re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username))

def build_input_row(data):
    age = clamp(safe_int(data.get("age"), 18), 15, 35)
    tenth_percentage = clamp(safe_float(data.get("tenth_percentage"), 70), 0, 100)
    twelfth_or_diploma_percentage = clamp(safe_float(data.get("twelfth_or_diploma_percentage"), 0), 0, 100)
    graduation_percentage = clamp(safe_float(data.get("graduation_percentage"), 0), 0, 100)

    return {
        "current_stage": sanitize_text(data.get("current_stage"), "Pursuing_Diploma"),
        "current_course_or_class": sanitize_text(data.get("current_course_or_class"), "Diploma_CSE"),
        "age": age,
        "gender": sanitize_text(data.get("gender"), "Male"),

        "tenth_percentage": tenth_percentage,
        "twelfth_or_diploma_percentage": twelfth_or_diploma_percentage,
        "graduation_percentage": graduation_percentage,

        "math_score": clamp(safe_int(data.get("math_score"), 5), 1, 10),
        "programming_score": clamp(safe_int(data.get("programming_score"), 5), 1, 10),
        "communication_score": clamp(safe_int(data.get("communication_score"), 5), 1, 10),
        "logical_reasoning_score": clamp(safe_int(data.get("logical_reasoning_score"), 5), 1, 10),
        "creativity_score": clamp(safe_int(data.get("creativity_score"), 5), 1, 10),
        "leadership_score": clamp(safe_int(data.get("leadership_score"), 5), 1, 10),
        "teamwork_score": clamp(safe_int(data.get("teamwork_score"), 5), 1, 10),
        "problem_solving_score": clamp(safe_int(data.get("problem_solving_score"), 5), 1, 10),

        "coding_interest": clamp(safe_int(data.get("coding_interest"), 5), 1, 10),
        "design_interest": clamp(safe_int(data.get("design_interest"), 5), 1, 10),
        "business_interest": clamp(safe_int(data.get("business_interest"), 5), 1, 10),
        "healthcare_interest": clamp(safe_int(data.get("healthcare_interest"), 1), 1, 10),
        "research_interest": clamp(safe_int(data.get("research_interest"), 5), 1, 10),
        "management_interest": clamp(safe_int(data.get("management_interest"), 5), 1, 10),
        "finance_interest": clamp(safe_int(data.get("finance_interest"), 3), 1, 10),
        "education_interest": clamp(safe_int(data.get("education_interest"), 3), 1, 10),

        "cloud_interest": clamp(safe_int(data.get("cloud_interest"), 5), 1, 10),
        "security_interest": clamp(safe_int(data.get("security_interest"), 3), 1, 10),
        "data_interest": clamp(safe_int(data.get("data_interest"), 7), 1, 10),

        "preferred_work_type": sanitize_text(data.get("preferred_work_type"), "Software Development"),
        "preferred_subroles": sanitize_text(data.get("preferred_subroles"), "Web Developer"),
        "preferred_domain": sanitize_text(data.get("preferred_domain"), "IT"),
        "personality_type": sanitize_text(data.get("personality_type"), "Ambivert"),

        "certifications_count": clamp(safe_int(data.get("certifications_count"), 0), 0, 20),
        "project_count": clamp(safe_int(data.get("project_count"), 0), 0, 20),
        "internship_experience": (
            str(data.get("internship_experience")).strip().capitalize()
            if str(data.get("internship_experience")).strip().lower() in ["yes", "no"]
            else clamp(safe_int(data.get("internship_experience"), 0), 0, 20)
        ),

        "favorite_subject": sanitize_text(data.get("favorite_subject"), "Programming"),
        "current_skills": sanitize_text(data.get("current_skills"), "Basic Computer Knowledge")
    }

def prepare_dataframe(input_row):
    input_df = pd.DataFrame([input_row])

    expected_columns = None
    if model is not None and hasattr(model, "feature_names_in_"):
        expected_columns = list(model.feature_names_in_)
        
    if expected_columns is None:
        expected_columns = [
            'age', 'tenth_percentage', 'twelfth_or_diploma_percentage', 'math_score', 
            'programming_score', 'communication_score', 'logical_reasoning_score', 
            'creativity_score', 'leadership_score', 'teamwork_score', 
            'problem_solving_score', 'coding_interest', 'design_interest', 
            'data_interest', 'business_interest', 'security_interest', 
            'cloud_interest', 'certifications_count', 'project_count', 
            'gender_Female', 'gender_Male', 'gender_Other', 
            'preferred_work_type_Analytical', 'preferred_work_type_Creative', 
            'preferred_work_type_Management', 'preferred_work_type_Technical', 
            'preferred_domain_AI-ML', 'preferred_domain_Cloud', 'preferred_domain_Data', 
            'preferred_domain_Security', 'preferred_domain_Web', 
            'personality_type_Analytical', 'personality_type_Creative', 
            'personality_type_Leader', 'personality_type_Logical', 
            'internship_experience_No', 'internship_experience_Yes', 
            'favorite_subject_DBMS', 'favorite_subject_Math', 
            'favorite_subject_Python', 'favorite_subject_Statistics', 
            'favorite_subject_Web'
        ]

    categorical_cols = input_df.select_dtypes(include=["object", "string"]).columns
    needs_dummies = any(col not in expected_columns for col in categorical_cols)

    if needs_dummies:
        input_df = pd.get_dummies(input_df, columns=categorical_cols)

    input_df = input_df.reindex(columns=expected_columns, fill_value=0)

    return input_df

def get_top_predictions(probabilities, encoder=None, model=None, top_n=3):
    top_idx = np.argsort(probabilities)[::-1][:top_n]
    results = []

    for i in top_idx:
        career_name = None
        
        if model is not None and hasattr(model, "classes_"):
            try:
                career_name = model.classes_[i]
            except Exception:
                pass
                
        if career_name is None and encoder is not None:
            try:
                career_name = encoder.inverse_transform([i])[0]
            except Exception:
                pass
                
        if career_name is None:
            career_name = str(i)

        results.append({
            "career": str(career_name),
            "score": f"{probabilities[i] * 100:.2f}%"
        })

    return results

def get_skill_recommendations(input_row):
    skills_needed = []

    if input_row["programming_score"] <= 3:
        skills_needed.append("Python")
    if input_row["communication_score"] <= 3:
        skills_needed.append("Communication")
    if input_row["logical_reasoning_score"] <= 3:
        skills_needed.append("Logical Reasoning")
    if input_row["problem_solving_score"] <= 3:
        skills_needed.append("Problem Solving")
    if input_row["coding_interest"] >= 7:
        skills_needed.append("JavaScript")
    if input_row["data_interest"] >= 7:
        skills_needed.append("SQL")
    if input_row["cloud_interest"] >= 7:
        skills_needed.append("Cloud")
    if input_row["security_interest"] >= 7:
        skills_needed.append("Cyber Security")
    if input_row["project_count"] == 0:
        skills_needed.append("Projects")
    if input_row["internship_experience"] == 0:
        skills_needed.append("Internships")

    return list(dict.fromkeys(skills_needed))

# =========================
# ROUTES
# =========================
@app.route("/")
def home():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", user_name=session["user"])

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        # Support both fields to stay compatible with existing templates.
        username = request.form.get("username", "").strip() or request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()

        if username in users and users[username] == password:
            session["user"] = username
            return redirect(url_for("home"))
        else:
            return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        if username == "" or password == "":
            return render_template("signup.html", error="Please fill all fields.")

        if not is_valid_username(username):
            return render_template("signup.html", error="Username must be 3-32 chars and use letters, numbers, _, -, or .")

        if len(password) < 6:
            return render_template("signup.html", error="Password must be at least 6 characters.")

        if username in users:
            return render_template("signup.html", error="Username already exists.")

        if password != confirm_password:
            return render_template("signup.html", error="Passwords do not match.")

        users[username] = password
        return redirect(url_for("login"))

    return render_template("signup.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "user" not in session:
            return jsonify({"error": "Unauthorized access. Please login first."}), 401

        if model is None:
            return jsonify({
                "error": f"Model file not loaded. Put model.pkl inside: {BASE_DIR}"
            }), 500

        if not request.is_json:
            return jsonify({"error": "Invalid request. JSON body is required."}), 400

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload."}), 400

        input_row = build_input_row(data)
        input_df = prepare_dataframe(input_row)

        prediction = model.predict(input_df)[0]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            confidence = f"{np.max(probabilities) * 100:.2f}%"
            top3 = get_top_predictions(probabilities, label_encoder, model=model, top_n=3)
        else:
            confidence = "Prediction generated"
            top3 = []

        if label_encoder is not None and isinstance(prediction, (int, np.integer)):
            try:
                predicted_career = label_encoder.inverse_transform([prediction])[0]
            except Exception:
                predicted_career = str(prediction)
        else:
            predicted_career = str(prediction)

        if not top3:
            top3 = [{"career": str(predicted_career), "score": confidence}]

        skills_needed = get_skill_recommendations(input_row)

        return jsonify({
            "career": str(predicted_career),
            "confidence": confidence,
            "top3": top3,
            "skills_needed": skills_needed
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=False)

openai_client = None
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()

if OPENAI_API_KEY:
    try:
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
        print("OpenAI client initialized successfully.")
    except Exception as e:
        print("OpenAI client initialization failed:", e)
else:
    print("OPENAI_API_KEY not found. Chatbot will stay disabled.")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        if "user" not in session:
            return jsonify({"error": "Unauthorized access. Please login first."}), 401

        if openai_client is None:
            return jsonify({"error": "Chatbot is not configured. API key missing."}), 500

        if not request.is_json:
            return jsonify({"error": "Invalid request. JSON body is required."}), 400

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload."}), 400

        user_message = str(data.get("message", "")).strip()
        predicted_career = str(data.get("career", "")).strip()

        if not user_message:
            return jsonify({"error": "Please enter a message."}), 400

        system_prompt = (
            "You are a career guidance assistant for students. "
            "Answer only about careers, skills, certifications, internships, projects, learning roadmap, "
            "interview preparation, and higher education guidance. "
            "Keep answers simple, practical, and student-friendly. "
            "If the user asks something unrelated, politely bring the conversation back to career guidance."
        )

        context_text = ""
        if predicted_career:
            context_text = f"The user's predicted career is: {predicted_career}."

        response = openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{context_text}\nUser question: {user_message}"}
            ],
            temperature=0.7,
            max_completion_tokens=300
        )

        reply = response.choices[0].message.content.strip()

        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"error": f"Chat error: {str(e)}"}), 400