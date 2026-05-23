from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import String, DateTime, Enum, Text, ForeignKey, func, Date
from datetime import datetime
from typing import Optional, List
import enum
from app.core.config import settings


class Base(DeclarativeBase):
    pass


class AppointmentStatus(str, enum.Enum):
    SCHEDULED   = "scheduled"
    CANCELLED   = "cancelled"
    COMPLETED   = "completed"
    RESCHEDULED = "rescheduled"


class Patient(Base):
    __tablename__ = "patients"

    id         : Mapped[int]           = mapped_column(primary_key=True, index=True)
    name       : Mapped[str]           = mapped_column(String(200))
    phone      : Mapped[Optional[str]] = mapped_column(String(20),  unique=True, index=True)
    email      : Mapped[Optional[str]] = mapped_column(String(200), unique=True, index=True)
    created_at : Mapped[datetime]      = mapped_column(DateTime, server_default=func.now())

    appointments : Mapped[List["Appointment"]]    = relationship("Appointment",    back_populates="patient")
    documents    : Mapped[List["PatientDocument"]] = relationship("PatientDocument", back_populates="patient")


class Appointment(Base):
    __tablename__ = "appointments"

    id               : Mapped[int]               = mapped_column(primary_key=True, index=True)
    patient_id       : Mapped[int]               = mapped_column(ForeignKey("patients.id"))
    doctor_name      : Mapped[str]               = mapped_column(String(200))
    department       : Mapped[str]               = mapped_column(String(100))
    appointment_date : Mapped[str]               = mapped_column(String(50))   # keep as string for flexibility
    time_slot        : Mapped[str]               = mapped_column(String(50))
    status           : Mapped[AppointmentStatus] = mapped_column(
                           Enum(AppointmentStatus), default=AppointmentStatus.SCHEDULED
                       )
    notes            : Mapped[Optional[str]]     = mapped_column(Text, nullable=True)
    cancel_reason    : Mapped[Optional[str]]     = mapped_column(Text, nullable=True)
    created_at       : Mapped[datetime]          = mapped_column(DateTime, server_default=func.now())
    updated_at       : Mapped[datetime]          = mapped_column(
                           DateTime, server_default=func.now(), onupdate=func.now()
                       )

    patient : Mapped["Patient"] = relationship("Patient", back_populates="appointments")


class PatientDocument(Base):
    """Stores per-patient uploaded document insights."""
    __tablename__ = "patient_documents"

    id           : Mapped[int]           = mapped_column(primary_key=True, index=True)
    patient_id   : Mapped[int]           = mapped_column(ForeignKey("patients.id"), index=True)
    filename     : Mapped[str]           = mapped_column(String(300))
    doc_type     : Mapped[Optional[str]] = mapped_column(String(100), nullable=True)   # lab report / prescription / …
    summary      : Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    key_findings : Mapped[Optional[str]] = mapped_column(Text, nullable=True)          # JSON string
    raw_text     : Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    uploaded_at  : Mapped[datetime]      = mapped_column(DateTime, server_default=func.now())

    patient : Mapped["Patient"] = relationship("Patient", back_populates="documents")


# ── Engine / Session ──────────────────────────────────────────────────────────
engine            = create_async_engine(settings.DATABASE_URL, echo=settings.DEBUG)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
