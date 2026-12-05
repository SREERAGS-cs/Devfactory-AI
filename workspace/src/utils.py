import re
from datetime import datetime
from typing import Tuple, List
import csv
import os


EMAIL_REGEX = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")
PHONE_REGEX = re.compile(r"^\+?\d{7,15}$")  # simple international format


def is_valid_email(email: str) -> bool:
    return bool(EMAIL_REGEX.fullmatch(email.strip()))


def is_valid_phone(phone: str) -> bool:
    return bool(PHONE_REGEX.fullmatch(phone.strip()))


def is_valid_date(date_str: str) -> bool:
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def validate_student_dict(data: dict) -> Tuple[bool, List[str]]:
    """
    Validate a dictionary representing a student.
    Returns (is_valid, list_of_error_messages)
    """
    errors = []

    required_fields = [
        "student_id",
        "first_name",
        "last_name",
        "date_of_birth",
        "email",
        "phone",
        "enrollment_date",
    ]

    for field in required_fields:
        if not data.get(field):
            errors.append(f"{field.replace('_', ' ').title()} is required.")

    if data.get("email") and not is_valid_email(data["email"]):
        errors.append("Invalid email format.")

    if data.get("phone") and not is_valid_phone(data["phone"]):
        errors.append("Invalid phone number format.")

    if data.get("date_of_birth") and not is_valid_date(data["date_of_birth"]):
        errors.append("Date of birth must be YYYY-MM-DD.")

    if data.get("enrollment_date") and not is_valid_date(data["enrollment_date"]):
        errors.append("Enrollment date must be YYYY-MM-DD.")

    return (len(errors) == 0, errors)


def ensure_data_dir():
    """Create the data directory if it does not exist."""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir