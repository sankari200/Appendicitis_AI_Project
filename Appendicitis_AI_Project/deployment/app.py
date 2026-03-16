from flask import Flask, render_template, request, redirect, url_for, session
import os
from inference import predict_image
from classifier.evaluate import evaluate_model

app = Flask(__name__)
app.secret_key = "appendicitis_secret"

# compute model performance metrics once at startup (may take a moment)
try:
    performance_metrics = evaluate_model()
    print("Loaded performance metrics:", performance_metrics)
except Exception as e:
    performance_metrics = None
    print(f"Warning: failed to compute performance metrics: {e}")

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'nii', 'dcm'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

users = {}  # simple in-memory auth


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------- LOGIN ---------------- #

@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if users.get(username) == password:
            session["user"] = username
            return redirect("/dashboard")

        return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")


# ---------------- SIGNUP ---------------- #

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        users[username] = password

        return redirect("/")

    return render_template("signup.html")


# ---------------- DASHBOARD ---------------- #

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():

    if "user" not in session:
        return redirect("/")

    if request.method == "POST":

        if "image" not in request.files:
            return render_template("dashboard.html", error="No file uploaded")

        file = request.files["image"]

        if file.filename == "":
            return render_template("dashboard.html", error="No file selected")

        if not allowed_file(file.filename):
            return render_template("dashboard.html",
                                   error="Allowed formats: JPG, PNG, NII, DCM")

        try:

            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # -------- RUN AI MODEL -------- #
            prediction = predict_image(filepath)

            return render_template(
                "result.html",
                result=prediction,
                filename=file.filename,
                image=filepath,
                performance_metrics=performance_metrics
            )

        except Exception as e:
            return render_template("dashboard.html",
                                   error=f"Error processing image: {str(e)}")

    return render_template("dashboard.html")


# ---------------- LOGOUT ---------------- #

@app.route("/logout")
def logout():

    session.pop("user", None)

    return redirect("/")


# ---------------- ERROR HANDLERS ---------------- #

@app.errorhandler(400)
def bad_request(error):
    return render_template("dashboard.html", error="Bad request"), 400


@app.errorhandler(500)
def internal_error(error):
    return render_template("dashboard.html", error="Server error"), 500


# ---------------- RUN APP ---------------- #

if __name__ == "__main__":
    app.run(debug=True)