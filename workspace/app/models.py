"""
SQLModel data models.
"""

from datetime import date
from typing import Optional

from sqlmodel import SQLModel, Field


class Student(SQLModel, table=True):
    """
    Represents a student record.
    """
    id: Optional[int] = Field(default=None, primary_key=True)
    student_id: str = Field(index=True, unique=True, max_length=20, description="Unique student identifier")
    first_name: str = Field(max_length=50)
    last_name: str = Field(max_length=50)
    dob: date = Field(description="Date of birth")
    email: str = Field(max_length=120, index=True)
    phone: str = Field(max_length=30)

    # Optional fields
    address: Optional[str] = Field(default=None, max_length=250)
    enrollment_date: Optional[date] = Field(default=None)
    notes: Optional[str] = Field(default=None, max_length=500)