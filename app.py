import csv
import io
import json
import os
import joblib
import numpy as np
import pandas as pd
from functools import wraps

from flask import (
    Flask, render_template, redirect, url_for,
    request, flash, Response, abort
)
from flask_login import (
    LoginManager, login_user, logout_user,
    login_required, current_user
)
from flask_wtf.csrf import CSRFProtect
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from config import Config
from models import db, User, Prediction, ModelLog

app = Flask(__name__)
app.config.from_object(Config)

db.init_app(app)
login_manager = LoginManager(app)
csrf = CSRFProtect(app)
login_manager.login_view = "login"
login_manager.login_message_category = "warning"

# --- Load Saved ML Pipeline ---
prep_bundle = joblib.load("saved_models/preprocessor.pkl")
preprocessor = prep_bundle["preprocessor"]
numeric_cols = prep_bundle["numeric_cols"]
categorical_cols = prep_bundle["categorical_cols"]
feature_names = prep_bundle["feature_names"]

best_bundle = joblib.load("saved_models/best_model.pkl")
best_model_name = best_bundle["name"]
best_model = best_bundle["model"]

iso_forest = joblib.load("saved_models/isolation_forest.pkl")
kmeans = joblib.load("saved_models/kmeans.pkl")

with open("saved_models/metrics.json", "r") as f:
    METRICS_DATA = json.load(f)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin():
            flash("Administrator access is required for that page.", "danger")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)
    return decorated


def compute_username_features(username: str):
    u = username.strip()
    length = len(u) if u else 10
    digits = sum(c.isdigit() for c in u)
    special = sum(not c.isalnum() for c in u)
    repeats = sum(1 for i in range(1, len(u)) if u[i] == u[i - 1])
    digit_ratio = digits / length if length > 0 else 0.0
    randomness = min(1.0, (digit_ratio * 0.6) + (special / max(length, 1) * 0.4))
    return length, digits, digit_ratio, special, repeats, randomness


# --- Public Routes ---
@app.route("/")
def index():
    return render_template("index.html", best_model_name=best_model_name, metrics=METRICS_DATA)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not all([full_name, username, email, password, confirm]):
            flash("All fields are required.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("An account with that email already exists.", "danger")
        elif User.query.filter_by(username=username).first():
            flash("That username is already taken.", "danger")
        else:
            # First registered user becomes Admin automatically
            role = "admin" if User.query.count() == 0 else "user"
            user = User(full_name=full_name, username=username, email=email, role=role)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            flash("Account created successfully! Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user, remember=remember)
            flash(f"Welcome back, {user.full_name}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("dashboard"))
        flash("Invalid email or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out securely.", "info")
    return redirect(url_for("login"))


# --- Authenticated User Routes ---
@app.route("/dashboard")
@login_required
def dashboard():
    preds = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    total = len(preds)
    real_count = sum(1 for p in preds if p.verdict == "Real")
    suspicious_count = sum(1 for p in preds if p.verdict == "Suspicious")
    fake_count = sum(1 for p in preds if p.verdict == "Fake")

    return render_template(
        "dashboard.html",
        total=total,
        real_count=real_count,
        suspicious_count=suspicious_count,
        fake_count=fake_count,
        recent=preds[:5],
        best_model_name=best_model_name,
    )


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    result = None
    if request.method == "POST":
        try:
            platform = request.form.get("platform", "Instagram")
            username_input = request.form.get("username_input", "user_sample")
            has_profile_pic = int(request.form.get("has_profile_pic", 1))
            bio_length = float(request.form.get("bio_length", 0))
            followers = float(request.form.get("followers", 0))
            following = float(request.form.get("following", 0))
            account_age_days = max(1.0, float(request.form.get("account_age_days", 1)))
            posts = float(request.form.get("posts", 0))
            suspicious_links = int(request.form.get("suspicious_links_in_bio", 0))
            verified = int(request.form.get("verified", 0))

            # Optional advanced behavioral sliders (with sensible defaults)
            caption_sim = float(request.form.get("caption_similarity_score", 0.2))
            content_sim = float(request.form.get("content_similarity_score", 0.2))
            follow_unfollow = float(request.form.get("follow_unfollow_rate", 0.1))
            spam_comments = float(request.form.get("spam_comments_rate", 0.05))
            generic_comments = float(request.form.get("generic_comment_rate", 0.1))

            # Engineered features
            ratio = followers / (following + 1.0)
            posts_per_day = posts / account_age_days
            u_len, u_digits, u_digit_ratio, u_special, u_repeats, u_rand = compute_username_features(username_input)

            row_dict = {
                "platform": platform,
                "has_profile_pic": has_profile_pic,
                "bio_length": bio_length,
                "username_randomness": u_rand,
                "followers": followers,
                "following": following,
                "follower_following_ratio": ratio,
                "account_age_days": account_age_days,
                "posts": posts,
                "posts_per_day": posts_per_day,
                "caption_similarity_score": caption_sim,
                "content_similarity_score": content_sim,
                "follow_unfollow_rate": follow_unfollow,
                "spam_comments_rate": spam_comments,
                "generic_comment_rate": generic_comments,
                "suspicious_links_in_bio": suspicious_links,
                "verified": verified,
                "username_length": u_len,
                "digits_count": u_digits,
                "digit_ratio": u_digit_ratio,
                "special_char_count": u_special,
                "repeat_char_count": u_repeats,
            }

            input_df = pd.DataFrame([row_dict])[numeric_cols + categorical_cols]
            X_proc = preprocessor.transform(input_df)

            # 1. Supervised prediction
            p_fake = float(best_model.predict_proba(X_proc)[0][1])

            # 2. Unsupervised anomaly & cluster
            is_anomaly = bool(iso_forest.predict(X_proc)[0] == -1)
            cluster_id = int(kmeans.predict(X_proc)[0])

            # 3. Hybrid Verdict Logic (tightened)
            if p_fake >= 0.70:
                verdict = "Fake"
            elif p_fake >= 0.40 or (p_fake >= 0.15 and is_anomaly):
                verdict = "Suspicious"
            else:
                verdict = "Real"

            # Save to DB
            record = Prediction(
                user_id=current_user.id,
                platform=platform,
                username_input=username_input,
                has_profile_pic=has_profile_pic,
                bio_length=bio_length,
                followers=followers,
                following=following,
                account_age_days=account_age_days,
                posts=posts,
                suspicious_links_in_bio=suspicious_links,
                verified=verified,
                fake_probability=round(p_fake, 4),
                is_anomaly=is_anomaly,
                cluster_id=cluster_id,
                verdict=verdict,
            )
            db.session.add(record)
            db.session.commit()

            # Build readable influencing factors
            factors = []
            if u_digit_ratio > 0.3:
                factors.append(f"High digit ratio in username ({u_digit_ratio:.0%})")
            if has_profile_pic == 0:
                factors.append("Missing profile picture")
            if suspicious_links == 1:
                factors.append("Suspicious external link in bio")
            if ratio < 0.2:
                factors.append(f"Low follower-to-following ratio ({ratio:.2f})")
            if verified == 1:
                factors.append("Verified account badge present")
            if not factors:
                factors.append("Profile metrics fall within standard user ranges")

            # --- EXPLAINABLE AI (Per-Account Factor Contributions) ---
            if hasattr(best_model, "feature_importances_"):
                importances = best_model.feature_importances_
                contributions = np.abs(X_proc[0]) * importances
                top_idx = np.argsort(contributions)[::-1][:6]
                xai_labels = [feature_names[i].replace("_", " ").title() for i in top_idx]
                total_c = float(np.sum(contributions[top_idx])) or 1.0
                xai_values = [round(float(contributions[i] / total_c * 100), 1) for i in top_idx]
            else:
                xai_labels, xai_values = [], []

            result = {
                "verdict": verdict,
                "risk_pct": round(p_fake * 100, 2),
                "is_anomaly": is_anomaly,
                "cluster_id": cluster_id,
                "factors": factors,
                "model_name": best_model_name,
                "record_id": record.id,
                "xai_labels": xai_labels,
                "xai_values": xai_values,
            }
        except ValueError:
            flash("Please enter valid numeric values for all account fields.", "danger")

    return render_template("analyze.html", result=result)


@app.route("/history")
@login_required
def history():
    preds = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", predictions=preds)


@app.route("/history/delete/<int:pred_id>", methods=["POST"])
@login_required
def delete_prediction(pred_id):
    pred = db.session.get(Prediction, pred_id)
    if not pred or (pred.user_id != current_user.id and not current_user.is_admin()):
        abort(403)
    db.session.delete(pred)
    db.session.commit()
    flash("Prediction record deleted.", "info")
    return redirect(url_for("history"))


@app.route("/history/export")
@login_required
def export_history():
    preds = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Platform", "Username", "Fake Probability", "Anomaly", "Cluster", "Verdict", "Date"])
    for p in preds:
        writer.writerow([
            p.id, p.platform, p.username_input,
            f"{p.fake_probability:.4f}", p.is_anomaly, p.cluster_id,
            p.verdict, p.created_at.strftime("%Y-%m-%d %H:%M")
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=scan_history.csv"},
    )


@app.route("/report/<int:pred_id>")
@login_required
def download_report(pred_id):
    pred = db.session.get(Prediction, pred_id)
    if not pred or (pred.user_id != current_user.id and not current_user.is_admin()):
        abort(403)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    w, h = letter

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, h - 60, "CyberShield Analytics - Security Report")
    c.setFont("Helvetica", 10)
    c.drawString(50, h - 78, f"Report ID: #{pred.id}   |   Generated: {pred.created_at.strftime('%Y-%m-%d %H:%M UTC')}")
    c.line(50, h - 88, w - 50, h - 88)

    # Verdict Summary
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, h - 120, f"Verdict: {pred.verdict.upper()}   ({pred.fake_probability * 100:.2f}% Fake Risk)")
    c.setFont("Helvetica", 11)
    c.drawString(50, h - 142, f"Supervised Model: {best_model_name}")
    c.drawString(50, h - 160, f"K-Means Cluster: Cluster {pred.cluster_id}")
    c.drawString(50, h - 178, f"Isolation Forest Anomaly: {'YES (Unusual)' if pred.is_anomaly else 'NO (Normal)'}")

    # Account Attributes
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, h - 215, "Submitted Account Attributes")
    c.setFont("Helvetica", 11)
    rows = [
        ("Platform", pred.platform),
        ("Username", pred.username_input),
        ("Has Profile Picture", "Yes" if pred.has_profile_pic else "No"),
        ("Verified Badge", "Yes" if pred.verified else "No"),
        ("Suspicious Bio Link", "Yes" if pred.suspicious_links_in_bio else "No"),
        ("Followers", str(int(pred.followers))),
        ("Following", str(int(pred.following))),
        ("Total Posts", str(int(pred.posts))),
        ("Account Age (days)", str(int(pred.account_age_days))),
        ("Bio Length (chars)", str(int(pred.bio_length))),
    ]
    y = h - 238
    for label, val in rows:
        c.drawString(60, y, f"{label}:")
        c.drawString(220, y, val)
        y -= 18

    # Footer
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, 50, "Generated by Machine Learning Based Cyber Security Analytics System.")
    c.showPage()
    c.save()

    buffer.seek(0)
    return Response(
        buffer.getvalue(),
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment;filename=security_report_{pred.id}.pdf"},
    )


@app.route("/analytics")
@login_required
def analytics():
    return render_template("analytics.html", metrics=METRICS_DATA)


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "POST":
        action = request.form.get("action")
        if action == "update_info":
            new_name = request.form.get("full_name", "").strip()
            if new_name:
                current_user.full_name = new_name
                db.session.commit()
                flash("Profile updated.", "success")
        elif action == "change_password":
            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            if not current_user.check_password(current_pw):
                flash("Current password is incorrect.", "danger")
            elif len(new_pw) < 6:
                flash("New password must be at least 6 characters.", "danger")
            else:
                current_user.set_password(new_pw)
                db.session.commit()
                flash("Password changed successfully.", "success")
    return render_template("profile.html")


# --- Admin Only Route ---
@app.route("/admin")
@login_required
@admin_required
def admin():
    users = User.query.order_by(User.created_at.desc()).all()
    all_preds = Prediction.query.order_by(Prediction.created_at.desc()).limit(50).all()
    return render_template("admin.html", users=users, predictions=all_preds, metrics=METRICS_DATA)


# --- Initialize DB & Seed Model Logs ---
with app.app_context():
    db.create_all()
    if ModelLog.query.count() == 0:
        for r in METRICS_DATA["results"]:
            db.session.add(ModelLog(
                model_name=r["model"],
                accuracy=r["accuracy"],
                precision=r["precision"],
                recall=r["recall"],
                f1_score=r["f1_score"],
                roc_auc=r["roc_auc"],
            ))
        db.session.commit()


if __name__ == "__main__":
    app.run(debug=True)