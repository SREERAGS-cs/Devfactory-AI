"""
Data model for a Student.
"""

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class Student:
    student_id: str
    first_name: str
    last_name: str
    date_of_birth: date
    email: str
    phone: str
    enrollment_date: date
    notes: Optional[str] = None