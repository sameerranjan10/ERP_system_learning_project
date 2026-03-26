import os
import glob
import time
from typing import Any, Dict, List
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_file,
    flash,
    session,
    jsonify,
)
from flask_cors import CORS
from werkzeug.utils import secure_filename
import pandas as pd
import json

# optional: used in demo fallback scoring if model missing (not required if using model_utils)
import numpy as np

# Use simple import since model_utils.py is assumed to be in the same directory/PYTHONPATH
import model_utils 

# Use non-GUI backend for matplotlib (not strictly used here but kept for compatibility)
import matplotlib

matplotlib.use("Agg")

# ---- Paths & Config ----
BASE_DIR = os.getcwd()
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULTS_FOLDER = os.path.join(BASE_DIR, "results")
DATA_FOLDER = os.path.join(BASE_DIR, "data")
MODELS_FOLDER = os.path.join(BASE_DIR, "models")
TEMPLATE_FOLDER = os.path.join(BASE_DIR, "MultipleFiles")  # Unified template folder

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder=TEMPLATE_FOLDER)
CORS(app)
app.secret_key = "replace-this-with-a-real-secret"  # IMPORTANT: Change this to a strong random key!
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'  # Fix session issues in modern browsers

# Load dataset for student dashboard
STUDENTS_JSON_PATH = os.path.join(TEMPLATE_FOLDER, "students.json")
students: Dict[str, Dict[str, Any]] = {}

# --- New: Teacher Data Placeholder ---
TEACHERS: Dict[str, Dict[str, Any]] = {
    "UNIF001": {
        "Faculty ID": "UNIF001",
        "Name": "Dr. Smith",
        "Department": "CSE",
        "Password": "passF001"
    }
}
# ------------------------------------

def load_students_data():
    global students
    if not os.path.isfile(STUDENTS_JSON_PATH):
        print(f"Error: students.json not found at {STUDENTS_JSON_PATH}. Creating dummy data...")
        # Create dummy sample data to prevent crashes
        dummy_data = {
            "UNIA001": {
                "Student ID": "UNIA001",
                "Name": "Student A1",
                "Section": "CSE-A",
                "Password": "passA001",
                "Overall": 72,
                "Trend": [72, 78, 78, 79, 90, 84, 88],
                "Math": 87,
                "DBMS": 83,
                "OS": 79,
                "ML": 92,
                "Networks": 95
            },
            "UNIA002": {
                "Student ID": "UNIA002",
                "Name": "Student A2",
                "Section": "CSE-B",
                "Password": "passA002",
                "Overall": 83,
                "Trend": [83, 77, 94, 72, 73, 78, 90],
                "Math": 81,
                "DBMS": 79,
                "OS": 95,
                "ML": 73,
                "Networks": 94
            }
        }
        os.makedirs(os.path.dirname(STUDENTS_JSON_PATH), exist_ok=True)
        with open(STUDENTS_JSON_PATH, 'w') as f:
            json.dump(dummy_data, f, indent=4)
        students = dummy_data
        print("✅ Dummy students data created and loaded.")
        return
    
    try:
        with open(STUDENTS_JSON_PATH, 'r', encoding='utf-8') as f:
            students = json.load(f)
        print("✅ Students data loaded successfully.")
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}. Creating dummy data...")
        load_students_data()  # Fallback to dummy

# Initialize data on first request
@app.before_first_request
def initialize():
    load_students_data()

# Decorator to check if STUDENT is logged in
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'student_id' not in session and 'teacher_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login_route'))
        return f(*args, **kwargs)
    return decorated_function

# Decorator to check if TEACHER is logged in (used for teacher-specific routes)
def teacher_login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'teacher_id' not in session:
            flash('Please log in as a teacher to access this page.', 'warning')
            return redirect(url_for('login_route'))
        return f(*args, **kwargs)
    return decorated_function

# ---- Small helpers to guarantee JSON-serializable primitives (omitted for brevity) ----
def to_py_list(arr) -> List:
    """Convert pandas / numpy types to plain Python list with native types."""
    if arr is None:
        return []
    if hasattr(arr, "tolist"):
        arr = arr.tolist()
    # Now ensure native python types (simplified for display)
    if isinstance(arr, list):
        return [v for v in arr] 
    return arr


def jsonify_counts(d: Dict[Any, Any]) -> Dict[str, int]:
    """Ensure dict values are plain ints and keys strings."""
    out = {}
    for k, v in (d or {}).items():
        try:
            out[str(k)] = int(v)
        except Exception:
            out[str(k)] = 0
    return out


# ---- File utilities ----
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ----------------------------------------------------------------------
# ---- STARTUP & REDIRECTION ROUTES ----
# ----------------------------------------------------------------------

@app.route("/")
def root_redirect():
    """Redirects the base URL to the appropriate dashboard or login."""
    if 'student_id' in session:
        return redirect(url_for('student_dashboard'))
    if 'teacher_id' in session:
        return redirect(url_for('teacher_dashboard'))
        
    return redirect(url_for("login_route")) # Send everyone else to login

# NOTE: The old index route is now the dedicated Prediction Page
@app.route("/index")
@login_required # Accessible by both student and teacher after login
def index():
    """Prediction Page (Links to Upload, Train, and Report)."""
    return render_template("index.html")

# ----------------------------------------------------------------------
# ---- LOGIN & DASHBOARD ROUTES ----
# ----------------------------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login_route():
    if request.method == "POST":
        try:
            data = request.get_json()
            if not data:
                return jsonify({"status": "error", "message": "Invalid JSON data"}), 400
            
            user_id = data.get("userId")
            password = data.get("password")
            user_type = data.get("userType") # NEW: Capture user type (student/teacher)

            if not user_id or not password or not user_type:
                return jsonify({"status": "error", "message": "User ID, password, and type required"}), 400

            # --- Authentication Logic ---
            if user_type == 'student':
                user_data = students.get(user_id)
                dashboard_route = 'student_dashboard'
                session_key = 'student_id'
            elif user_type == 'teacher':
                user_data = TEACHERS.get(user_id)
                dashboard_route = 'teacher_dashboard'
                session_key = 'teacher_id'
            else:
                return jsonify({"status": "error", "message": "Invalid user type"}), 400
            
            # Check credentials and set session
            if user_data and user_data.get("Password") == password:
                session[session_key] = user_id
                session['user_name'] = user_data.get("Name")
                return jsonify({"status": "success", "redirect": url_for(dashboard_route)})
            else:
                return jsonify({"status": "error", "message": "Invalid credentials"}), 401

        except Exception as e:
            print(f"Login error: {e}")
            return jsonify({"status": "error", "message": "Server error during login"}), 500
    
    # GET: Serve login page
    return render_template('login.html') 

@app.route("/student_dashboard")
@login_required
def student_dashboard():
    student_id = session.get('student_id')
    student = students.get(student_id)

    if not student:
        flash("Student data not found.", "danger")
        return redirect(url_for('login_route'))

    # Prepare data for rendering
    context = {
        "student_id": student.get("Student ID"),
        "name": student.get("Name"),
        "section": student.get("Section"),
        "overall": student.get("Overall"),
        "trend": to_py_list(student.get("Trend")),
        "subjects": {
            "Math": student.get("Math"),
            "DBMS": student.get("DBMS"),
            "OS": student.get("OS"),
            "ML": student.get("ML"),
            "Networks": student.get("Networks"),
        }
    }

    return render_template("dashboard.html", **context)

@app.route("/teacher_dashboard")
@teacher_login_required
def teacher_dashboard():
    """Teacher's specific dashboard view."""
    teacher_id = session.get('teacher_id')
    teacher = TEACHERS.get(teacher_id)

    # Context can include any necessary data for teacher.html
    context = {
        "teacher_id": teacher.get("Faculty ID"),
        "name": teacher.get("Name"),
        "department": teacher.get("Department"),
    }
    
    # NOTE: You will need a 'teacher.html' template in your MultipleFiles folder.
    return render_template("teacher.html", **context)


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('login_route'))

# ----------------------------------------------------------------------
# ---- PREDICTION UTILITY ROUTES (Remains largely the same) ----
# ----------------------------------------------------------------------

# The following routes are protected by @login_required 
# and are intended to be accessed via the /index page.

@app.route("/train")
@login_required
def train():
    """Train model (delegates to train_model.train_and_save). Requires login."""
    try:
        import train_model

        train_model.train_and_save()
        flash("Model trained and saved successfully.", "success")
    except Exception as e:
        flash(f"Model training failed: {e}", "danger")
    return redirect(url_for("index"))


@app.route("/download_sample")
@login_required
def download_sample():
    """Return the sample CSV produced by training helper (if present). Requires login."""
    sample = os.path.join(DATA_FOLDER, "students_sample.csv")
    if not os.path.exists(sample):
        flash("Sample dataset not found. Run Train to generate it.", "warning")
    return send_file(sample, as_attachment=True, download_name="students_sample.csv")


@app.route("/download/<filename>")
@login_required
def download(filename):
    """Download a result file saved under results/. Requires login."""
    path = os.path.join(RESULTS_FOLDER, filename)
    if not os.path.exists(path):
        flash("File not found.", "warning")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name=filename)


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    """Handles file upload, prediction, and displays results."""
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("file")
    threshold = request.form.get("threshold", 40)
    
    # ... (File handling and prediction logic remains the same)
    
    try:
        threshold = float(threshold)
    except Exception:
        threshold = 40.0

    if not file or file.filename == "":
        flash("No file selected", "warning")
        return redirect(request.url)

    if not allowed_file(file.filename):
        flash("Invalid file type. Use CSV or Excel.", "warning")
        return redirect(request.url)

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # Read file
    try:
        if filename.lower().endswith(".csv"):
            df = pd.read_csv(save_path)
        else:
            df = pd.read_excel(save_path)
    except Exception as e:
        flash(f"Error reading file: {e}", "danger")
        return redirect(request.url)

    # Try to predict using trained model
    try:
        results_df = model_utils.predict_df(df, threshold=threshold)
    except FileNotFoundError as fnf:
        # Fallback logic for missing model
        flash(str(fnf), "warning")
        fallback_ok = all(c in df.columns for c in ["Attendance", "Study_Hours", "Past_Result"])
        if fallback_ok:
            try:
                df_c = df.copy()
                df_c["Attendance"] = pd.to_numeric(df_c["Attendance"], errors="coerce").fillna(0)
                df_c["Study_Hours"] = pd.to_numeric(df_c["Study_Hours"], errors="coerce").fillna(0)
                df_c["Past_Result"] = pd.to_numeric(df_c["Past_Result"], errors="coerce").fillna(0)
                rng = np.random.default_rng(seed=int(time.time()) % 2**32)
                noise = rng.integers(-5, 6, size=len(df_c))
                df_c["Predicted_Score"] = (
                    df_c["Attendance"] * 0.3 + df_c["Study_Hours"] * 0.4 + df_c["Past_Result"] * 0.3 + noise
                ).clip(0, 100).round(2)
                df_c["Risk"] = df_c["Predicted_Score"] < threshold
                df_c["Risk_Label"] = df_c["Risk"].map({True: "HIGH", False: "LOW"})
                df_c["Model_Used"] = "fallback"
                results_df = df_c
                flash("Used a fallback scorer because a model file was missing. Train model for better predictions.", "info")
            except Exception as e:
                flash(f"Fallback scoring failed: {e}", "danger")
                return redirect(request.url)
        else:
            return redirect(url_for("index"))
    except ValueError as ve:
        flash(f"Prediction error: {ve}", "danger")
        return redirect(request.url)
    except Exception as e:
        flash(f"Unexpected prediction error: {e}", "danger")
        return redirect(request.url)

    # Save results
    timestamp = int(time.time())
    out_name = f"predictions_{timestamp}.xlsx"
    out_path = os.path.join(RESULTS_FOLDER, out_name)
    try:
        results_df.to_excel(out_path, index=False)
    except Exception as e:
        flash(f"Error saving results file: {e}", "danger")
        return redirect(request.url)

    # Prepare preview table
    preview_html = results_df.head(200).to_html(classes="table bg-purple-400/20", index=False)

    return render_template("results.html", table_html=preview_html, download_url=url_for("download", filename=out_name))


@app.route("/model_report")
@login_required
def model_report():
    """Generates and displays the model report charts."""
    # ... (Report logic remains the same)
    prediction_files = (
        glob.glob(os.path.join(RESULTS_FOLDER, "predictions_*.xlsx"))
        + glob.glob(os.path.join(RESULTS_FOLDER, "predictions_*.csv"))
    )

    if not prediction_files:
        flash("No predictions available. Upload a file first.", "warning")
        # Render page with empty data so the template loads
        return render_template(
            "model_report.html",
            file_name="(none)",
            scores=[],
            risk_counts={},
            show_semester_charts=False,
            semesters=[],
            avg_scores_list=[],
            high_counts=[],
            low_counts=[],
        )

    latest_file = max(prediction_files, key=os.path.getctime)

    # read latest file
    try:
        if latest_file.lower().endswith(".csv"):
            df = pd.read_csv(latest_file)
        else:
            df = pd.read_excel(latest_file)
    except Exception as e:
        flash(f"Error reading latest predictions: {e}", "danger")
        return redirect(url_for("index"))

    # ... (Score and Risk normalization logic remains the same)
    if "Predicted_Score" not in df.columns and "Exam_Score" in df.columns:
        df = df.rename(columns={"Exam_Score": "Predicted_Score"})
    
    if "Predicted_Score" not in df.columns:
        try:
            df = model_utils.predict_df(df)
        except Exception:
            # Last resort: try simple calculation if raw features exist
            if all(c in df.columns for c in ["Attendance", "Study_Hours", "Past_Result"]):
                df = df.copy()
                df["Attendance"] = pd.to_numeric(df["Attendance"], errors="coerce").fillna(0)
                df["Study_Hours"] = pd.to_numeric(df["Study_Hours"], errors="coerce").fillna(0)
                df["Past_Result"] = pd.to_numeric(df["Past_Result"], errors="coerce").fillna(0)
                df["Predicted_Score"] = (
                    df["Attendance"] * 0.3 + df["Study_Hours"] * 0.4 + df["Past_Result"] * 0.3
                ).clip(0, 100).round(2)
                df["Risk"] = df["Predicted_Score"] < 40
                df["Risk_Label"] = df["Risk"].map({True: "HIGH", False: "LOW"})
                df["Model_Used"] = "fallback"
            else:
                flash("Latest results file doesn't contain scores and cannot be interpreted.", "danger")
                return redirect(url_for("index"))

    # normalize risk labels (High/Low)
    if "Risk" in df.columns:
        if df["Risk"].dtype == bool:
            df["Risk"] = df["Risk"].map({True: "High", False: "Low"})
        else:
            df["Risk"] = df["Risk"].astype(str).apply(lambda s: "High" if "high" in s.lower() else "Low")

    # Prepare chart payload (JSON-safe)
    scores = to_py_list(df["Predicted_Score"] if "Predicted_Score" in df.columns else df.get("Exam_Score", []))
    risk_counts = jsonify_counts(df["Risk"].value_counts().to_dict() if "Risk" in df.columns else {})

    # Semester-based charts (if present)
    show_semester_charts = "Semester" in df.columns and df["Semester"].notna().any()
    semesters = []
    avg_scores_list = []
    high_counts = []
    low_counts = []

    if show_semester_charts:
        import re
        def sem_key(s):
            m = re.search(r"(\d+)", str(s))
            if m: return int(m.group(1))
            return 999

        sem_series = df["Semester"].fillna("").astype(str)
        unique_sems = sorted(set(sem_series.tolist()), key=sem_key)
        for sem in unique_sems:
            sem_df = df[sem_series == sem]
            if sem_df.empty: continue
            semesters.append(sem)
            avg_scores_list.append(round(float(sem_df["Predicted_Score"].mean()), 2))
            high_counts.append(int((sem_df["Risk"] == "High").sum()))
            low_counts.append(int((sem_df["Risk"] == "Low").sum()))

    ctx = {
        "file_name": os.path.basename(latest_file),
        "scores": to_py_list(scores),
        "risk_counts": risk_counts,
        "show_semester_charts": bool(show_semester_charts),
        "semesters": to_py_list(semesters),
        "avg_scores_list": to_py_list(avg_scores_list),
        "high_counts": to_py_list(high_counts),
        "low_counts": to_py_list(low_counts),
    }

    return render_template("model_report.html", **ctx)


if __name__ == "__main__":
    app.run(debug=True)