"""
Business logic layer – validates input and orchestrates repository calls.
"""

from datetime import date
from typing import List, Optional
import re
import logging

from .models import Student
from .repositories import StudentRepository

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Raised when input data fails validation."""
    pass


class StudentService:
    """
    Service exposing high‑level operations for the UI.
    """

    def __init__(self):
        self.repo = StudentRepository()

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_email(email: str) -> None:
        if not re.fullmatch(r"[^@]+@[^@]+\.[^@]+", email):
            raise ValidationError("Invalid email address.")

    @staticmethod
    def _validate_phone(phone: str) -> None:
        if not re.fullmatch(r"\+?\d{7,15}", phone):
            raise ValidationError("Phone number must contain 7‑15 digits, optional leading '+'.")

    @staticmethod
    def _validate_required_fields(data: dict) -> None:
        required = ["student_id", "first_name", "last_name", "dob", "email", "phone"]
        missing = [field for field in required if not data.get(field)]
        if missing:
            raise ValidationError(f"Missing required fields: {', '.join(missing)}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def list_students(self) -> List[Student]:
        return self.repo.get_all()

    def search_students(self, keyword: str) -> List[Student]:
        return self.repo.search(keyword)

    def add_student(self, data: dict) -> Student:
        """
        data: dict containing student fields (strings, dates, etc.)
        """
        self._validate_required_fields(data)
        self._validate_email(data["email"])
        self._validate_phone(data["phone"])

        # Ensure unique student_id
        if self.repo.get_by_student_code(data["student_id"]):
            raise ValidationError(f"Student ID '{data['student_id']}' already exists.")

        student = Student(**data)
        return self.repo.add(student)

    def update_student(self, student_id: int, data: dict) -> Student:
        existing = self.repo.get_by_id(student_id)
        if not existing:
            raise ValidationError("Student not found.")

        # If student_id (code) is being changed, ensure uniqueness
        new_code = data.get("student_id")
        if new_code and new_code != existing.student_id:
            if self.repo.get_by_student_code(new_code):
                raise ValidationError(f"Student ID '{new_code}' already exists.")

        # Validate fields if present
        if "email" in data:
            self._validate_email(data["email"])
        if "phone" in data:
            self._validate_phone(data["phone"])

        for key, value in data.items():
            setattr(existing, key, value)

        return self.repo.update(existing)

    def delete_student(self, student_id: int) -> None:
        student = self.repo.get_by_id(student_id)
        if not student:
            raise ValidationError("Student not found.")
        self.repo.delete(student)