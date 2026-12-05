"""
Authentication blueprint – login, logout, registration (admin only).
"""

from flask import Blueprint, request, jsonify, current_app
from flask_login import login_user, logout_user, login_required, current_user

from .models import User, RoleEnum, db
from .utils import admin_required

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


@auth_bp.route("/login", methods=["POST"])
def login():
    """
    JSON payload: {"username": "...", "password": "..."}
    """
    data = request.get_json() or {}
    username = data.get("username")
    password = data.get("password")
    if not username or not password:
        return {"error": "Username and password required"}, 400

    user = User.query.filter_by(username=username).first()
    if user and user.check_password(password):
        login_user(user)
        return {"message": "Logged in", "role": user.role.value}, 200
    return {"error": "Invalid credentials"}, 401


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return {"message": "Logged out"}, 200


@auth_bp.route("/register", methods=["POST"])
@admin_required
def register_user():
    """
    Admin creates a new user.
    JSON payload: {
        "username": "...",
        "password": "...",
        "role": "ADMIN|TEACHER|STUDENT",
        "first_name": "...",   # required for STUDENT
        "last_name": "...",
        "enrollment_number": "..."
    }
    """
    data = request.get_json() or {}
    username = data.get("username")
    password = data.get("password")
    role_str = data.get("role")

    if not all([username, password, role_str]):
        return {"error": "username, password and role are required"}, 400

    try:
        role = RoleEnum(role_str.upper())
    except ValueError:
        return {"error": f"Invalid role '{role_str}'"}, 400

    if User.query.filter_by(username=username).first():
        return {"error": "Username already exists"}, 400

    user = User(username=username, role=role)
    user.set_password(password)
    db.session.add(user)

    if role == RoleEnum.STUDENT:
        # Create linked Student record
        first_name = data.get("first_name")
        last_name = data.get("last_name")
        enrollment_number = data.get("enrollment_number")
        if not all([first_name, last_name, enrollment_number]):
            db.session.rollback()
            return {"error": "Student details missing"}, 400
        student = Student(
            user=user,
            first_name=first_name,
            last_name=last_name,
            enrollment_number=enrollment_number,
        )
        db.session.add(student)

    db.session.commit()
    return {"message": f"User {username} created", "role": role.value}, 201