from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()

class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    username = db.Column(db.String(64), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), default="user", nullable=False)  # 'user' or 'admin'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    predictions = db.relationship("Prediction", backref="owner", lazy=True, cascade="all, delete-orphan")

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def is_admin(self) -> bool:
        return self.role == "admin"


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)

    platform = db.Column(db.String(50), nullable=False)
    username_input = db.Column(db.String(100), default="")
    has_profile_pic = db.Column(db.Integer, nullable=False)
    bio_length = db.Column(db.Float, nullable=False)
    followers = db.Column(db.Float, nullable=False)
    following = db.Column(db.Float, nullable=False)
    account_age_days = db.Column(db.Float, nullable=False)
    posts = db.Column(db.Float, nullable=False)
    suspicious_links_in_bio = db.Column(db.Integer, nullable=False)
    verified = db.Column(db.Integer, nullable=False)

    fake_probability = db.Column(db.Float, nullable=False)  # 0.0 to 1.0
    is_anomaly = db.Column(db.Boolean, nullable=False)
    cluster_id = db.Column(db.Integer, nullable=False)
    verdict = db.Column(db.String(30), nullable=False)  # 'Real', 'Suspicious', 'Fake'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ModelLog(db.Model):
    __tablename__ = "model_logs"

    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(80), nullable=False)
    accuracy = db.Column(db.Float, nullable=False)
    precision = db.Column(db.Float, nullable=False)
    recall = db.Column(db.Float, nullable=False)
    f1_score = db.Column(db.Float, nullable=False)
    roc_auc = db.Column(db.Float, nullable=False)
    logged_at = db.Column(db.DateTime, default=datetime.utcnow)