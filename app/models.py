"""
SQLAlchemy models for the attendance system.
"""

from datetime import datetime
from enum import Enum

from flask_login import UserMixin
from . import db, login_manager, bcrypt


class RoleEnum(str, Enum):
    ADMIN = "ADMIN"
    TEACHER = "TEACHER"
    STUDENT = "STUDENT"


class User(UserMixin, db.Model):
    """Application users – admins, teachers, students."""
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(128), nullable=False)
    role = db.Column(db.Enum(RoleEnum), nullable=False)

    # Relationships
    teacher_courses = db.relationship(
        "Course", back_populates="teacher", lazy="dynamic"
    )
    student = db.relationship("Student", uselist=False, back_populates="user")

    def set_password(self, password: str):
        self.password_hash = bcrypt.generate_password_hash(password).decode("utf-8")

    def check_password(self, password: str) -> bool:
        return bcrypt.check_password_hash(self.password_hash, password)

    def is_admin(self):
        return self.role == RoleEnum.ADMIN

    def is_teacher(self):
        return self.role == RoleEnum.TEACHER

    def is_student(self):
        return self.role == RoleEnum.STUDENT


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


class Student(db.Model):
    """Student profile linked to a user account."""
    __tablename__ = "students"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False)
    first_name = db.Column(db.String(120), nullable=False)
    last_name = db.Column(db.String(120), nullable=False)
    enrollment_number = db.Column(db.String(50), unique=True, nullable=False)

    user = db.relationship("User", back_populates="student")
    enrollments = db.relationship("Enrollment", back_populates="student", lazy="dynamic")
    attendances = db.relationship("Attendance", back_populates="student", lazy="dynamic")

    @property
    def full_name(self):
        return f"{self.first_name} {self.last_name}"


class Course(db.Model):
    """A class/course taught by a teacher."""
    __tablename__ = "courses"

    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(20), unique=True, nullable=False)
    name = db.Column(db.String(200), nullable=False)
    teacher_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)

    teacher = db.relationship("User", back_populates="teacher_courses")
    enrollments = db.relationship("Enrollment", back_populates="course", lazy="dynamic")
    sessions = db.relationship("Session", back_populates="course", lazy="dynamic")


class Enrollment(db.Model):
    """Link a student to a course."""
    __tablename__ = "enrollments"
    __table_args__ = (db.UniqueConstraint("student_id", "course_id", name="uq_student_course"),)

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey("courses.id"), nullable=False)

    student = db.relationship("Student", back_populates="enrollments")
    course = db.relationship("Course", back_populates="enrollments")


class Session(db.Model):
    """A specific class meeting (date + optional period)."""
    __tablename__ = "sessions"

    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey("courses.id"), nullable=False)
    date = db.Column(db.Date, nullable=False, default=datetime.utcnow().date)

    course = db.relationship("Course", back_populates="sessions")
    attendances = db.relationship("Attendance", back_populates="session", lazy="dynamic")


class AttendanceStatus(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    LATE = "LATE"
    EXCUSED = "EXCUSED"


class Attendance(db.Model):
    """Attendance record for a student in a specific session."""
    __tablename__ = "attendances"
    __table_args__ = (db.UniqueConstraint("student_id", "session_id", name="uq_student_session"),)

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    session_id = db.Column(db.Integer, db.ForeignKey("sessions.id"), nullable=False)
    status = db.Column(db.Enum(AttendanceStatus), nullable=False, default=AttendanceStatus.PRESENT)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    student = db.relationship("Student", back_populates="attendances")
    session = db.relationship("Session", back_populates="attendances")