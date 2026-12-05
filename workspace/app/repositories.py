"""
Repository layer – direct interaction with the database.
"""

from typing import List, Optional
from sqlmodel import select
from .database import get_session
from .models import Student
import logging

logger = logging.getLogger(__name__)


class StudentRepository:
    """
    Encapsulates CRUD operations for Student entities.
    """

    @staticmethod
    def get_all() -> List[Student]:
        with get_session() as session:
            students = session.exec(select(Student).order_by(Student.id)).all()
            logger.debug(f"Fetched {len(students)} students.")
            return students

    @staticmethod
    def get_by_id(student_id: int) -> Optional[Student]:
        with get_session() as session:
            student = session.get(Student, student_id)
            logger.debug(f"Fetched student by id={student_id}: {student}")
            return student

    @staticmethod
    def get_by_student_code(code: str) -> Optional[Student]:
        with get_session() as session:
            stmt = select(Student).where(Student.student_id == code)
            student = session.exec(stmt).first()
            logger.debug(f"Fetched student by code={code}: {student}")
            return student

    @staticmethod
    def add(student: Student) -> Student:
        with get_session() as session:
            session.add(student)
            session.commit()
            session.refresh(student)
            logger.info(f"Added student: {student}")
            return student

    @staticmethod
    def update(student: Student) -> Student:
        with get_session() as session:
            session.add(student)  # add() works for both new and existing (merge)
            session.commit()
            session.refresh(student)
            logger.info(f"Updated student: {student}")
            return student

    @staticmethod
    def delete(student: Student) -> None:
        with get_session() as session:
            session.delete(student)
            session.commit()
            logger.info(f"Deleted student: {student}")

    @staticmethod
    def search(keyword: str) -> List[Student]:
        """
        Simple case‑insensitive search across student_id, first_name, last_name, email.
        """
        pattern = f"%{keyword.lower()}%"
        with get_session() as session:
            stmt = select(Student).where(
                (Student.student_id.ilike(pattern)) |
                (Student.first_name.ilike(pattern)) |
                (Student.last_name.ilike(pattern)) |
                (Student.email.ilike(pattern))
            )
            results = session.exec(stmt).all()
            logger.debug(f"Search for '{keyword}' returned {len(results)} results.")
            return results