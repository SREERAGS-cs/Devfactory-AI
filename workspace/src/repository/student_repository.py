"""
Repository layer handling direct DB operations for Student entities.
"""

import csv
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.models.student import Student
from src.repository.db import connection_context
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


class StudentRepository:
    @staticmethod
    def add(student: Student) -> None:
        sql = """
        INSERT INTO students (
            student_id, first_name, last_name,
            date_of_birth, email, phone,
            enrollment_date, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """
        with connection_context() as conn:
            conn.execute(
                sql,
                (
                    student.student_id,
                    student.first_name,
                    student.last_name,
                    student.date_of_birth.isoformat(),
                    student.email,
                    student.phone,
                    student.enrollment_date.isoformat(),
                    student.notes,
                ),
            )
            conn.commit()
        LOGGER.info("Added student %s", student.student_id)

    @staticmethod
    def get_all() -> List[Student]:
        sql = "SELECT * FROM students ORDER BY last_name, first_name;"
        with connection_context() as conn:
            rows = conn.execute(sql).fetchall()
        return [StudentRepository._row_to_student(r) for r in rows]

    @staticmethod
    def find_by_keyword(keyword: str) -> List[Student]:
        pattern = f"%{keyword.lower()}%"
        sql = """
        SELECT * FROM students
        WHERE LOWER(student_id) LIKE ?
           OR LOWER(first_name) LIKE ?
           OR LOWER(last_name) LIKE ?
           OR LOWER(email) LIKE ?
           OR LOWER(phone) LIKE ?
           OR LOWER(notes) LIKE ?
        ORDER BY last_name, first_name;
        """
        with connection_context() as conn:
            rows = conn.execute(
                sql,
                (pattern, pattern, pattern, pattern, pattern, pattern),
            ).fetchall()
        return [StudentRepository._row_to_student(r) for r in rows]

    @staticmethod
    def get_by_id(student_id: str) -> Optional[Student]:
        sql = "SELECT * FROM students WHERE student_id = ?;"
        with connection_context() as conn:
            row = conn.execute(sql, (student_id,)).fetchone()
        return StudentRepository._row_to_student(row) if row else None

    @staticmethod
    def update(student: Student) -> None:
        sql = """
        UPDATE students
        SET first_name = ?, last_name = ?, date_of_birth = ?, email = ?, phone = ?, enrollment_date = ?, notes = ?
        WHERE student_id = ?;
        """
        with connection_context() as conn:
            conn.execute(
                sql,
                (
                    student.first_name,
                    student.last_name,
                    student.date_of_birth.isoformat(),
                    student.email,
                    student.phone,
                    student.enrollment_date.isoformat(),
                    student.notes,
                    student.student_id,
                ),
            )
            conn.commit()
        LOGGER.info("Updated student %s", student.student_id)

    @staticmethod
    def delete(student_id: str) -> None:
        sql = "DELETE FROM students WHERE student_id = ?;"
        with connection_context() as conn:
            conn.execute(sql, (student_id,))
            conn.commit()
        LOGGER.info("Deleted student %s", student_id)

    @staticmethod
    def import_from_csv(csv_path: Path) -> List[Student]:
        """Parse CSV and return list of Student objects (does NOT insert)."""
        students = []
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    student = Student(
                        student_id=row["student_id"].strip(),
                        first_name=row["first_name"].strip(),
                        last_name=row["last_name"].strip(),
                        date_of_birth=datetime.strptime(row["date_of_birth"], "%Y-%m-%d").date(),
                        email=row["email"].strip(),
                        phone=row["phone"].strip(),
                        enrollment_date=datetime.strptime(row["enrollment_date"], "%Y-%m-%d").date(),
                        notes=row.get("notes", "").strip() or None,
                    )
                    students.append(student)
                except Exception as exc:
                    LOGGER.error("Failed to parse row %s: %s", row, exc)
                    raise ValueError(f"Invalid CSV format: {exc}") from exc
        return students

    @staticmethod
    def export_to_csv(csv_path: Path, students: List[Student]) -> None:
        fieldnames = [
            "student_id",
            "first_name",
            "last_name",
            "date_of_birth",
            "email",
            "phone",
            "enrollment_date",
            "notes",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in students:
                writer.writerow(
                    {
                        "student_id": s.student_id,
                        "first_name": s.first_name,
                        "last_name": s.last_name,
                        "date_of_birth": s.date_of_birth.isoformat(),
                        "email": s.email,
                        "phone": s.phone,
                        "enrollment_date": s.enrollment_date.isoformat(),
                        "notes": s.notes or "",
                    }
                )
        LOGGER.info("Exported %d students to %s", len(students), csv_path)

    @staticmethod
    def _row_to_student(row: sqlite3.Row) -> Student:
        return Student(
            student_id=row["student_id"],
            first_name=row["first_name"],
            last_name=row["last_name"],
            date_of_birth=datetime.strptime(row["date_of_birth"], "%Y-%m-%d").date(),
            email=row["email"],
            phone=row["phone"],
            enrollment_date=datetime.strptime(row["enrollment_date"], "%Y-%m-%d").date(),
            notes=row["notes"],
        )