"""
Tool/Function Calling Layer — All appointment-related operations.
These are called by the Tool Calling Agent in the LangGraph workflow.
"""
from datetime import datetime, timedelta
from typing import Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_
from app.db.database import Patient, Appointment, AppointmentStatus, AsyncSessionLocal
from loguru import logger
import random

# ─── Mock Data ────────────────────────────────────────────────────────────────

DOCTORS = {
    "Cardiologist": ["Dr. Priya Sharma", "Dr. Arjun Mehta"],
    "Orthopedics": ["Dr. Sanjay Gupta", "Dr. Neha Patel"],
    "Neurologist": ["Dr. Rahul Verma", "Dr. Ananya Krishnan"],
    "Pediatrics": ["Dr. Meera Iyer", "Dr. Vikram Singh"],
    "Dermatologist": ["Dr. Pooja Nair", "Dr. Karthik Rajan"],
    "General Medicine": ["Dr. Suresh Kumar", "Dr. Divya Menon"],
    "ENT": ["Dr. Anil Bose", "Dr. Sunita Rao"],
    "Gynecologist": ["Dr. Lakshmi Pillai", "Dr. Geeta Chakraborty"],
}

TIME_SLOTS = [
    "09:00 AM", "09:30 AM", "10:00 AM", "10:30 AM",
    "11:00 AM", "11:30 AM", "12:00 PM", "02:00 PM",
    "02:30 PM", "03:00 PM", "03:30 PM", "04:00 PM",
    "04:30 PM", "05:00 PM",
]


# ─── Tool Functions ────────────────────────────────────────────────────────────

async def fetch_slots(department: str, date: str) -> dict[str, Any]:
    """Fetch available appointment slots for a department on a given date."""
    logger.info(f"[TOOL] fetch_slots: department={department}, date={date}")
    department = department.capitalize()

    doctors = DOCTORS.get(department, DOCTORS["General Medicine"])

    # Simulate some booked slots
    available = {
        doctor: [slot for slot in TIME_SLOTS if random.random() > 0.3]
        for doctor in doctors
    }

    return {
        "success": True,
        "department": department,
        "date": date,
        "available_slots": available,
        "total_slots": sum(len(v) for v in available.values()),
    }


async def book_appointment(
    patient_name: str,
    phone: str,
    department: str,
    doctor_name: str,
    appointment_date: str,
    time_slot: str,
    notes: str = "",
) -> dict[str, Any]:
    """Book a new appointment for a patient."""
    logger.info(f"[TOOL] book_appointment: patient={patient_name}, doctor={doctor_name}")

    async with AsyncSessionLocal() as db:
        # Get or create patient
        patient = await _get_or_create_patient(db, patient_name, phone)

        # Create appointment
        appt = Appointment(
            patient_id=patient.id,
            doctor_name=doctor_name,
            department=department,
            appointment_date=appointment_date,
            time_slot=time_slot,
            status=AppointmentStatus.SCHEDULED,
            notes=notes,
        )
        db.add(appt)
        await db.commit()
        await db.refresh(appt)

        return {
            "success": True,
            "appointment_id": appt.id,
            "patient_name": patient.name,
            "doctor": doctor_name,
            "department": department,
            "date": appointment_date,
            "time": time_slot,
            "status": appt.status.value,
            "message": f"Appointment #{appt.id} successfully booked with {doctor_name} on {appointment_date} at {time_slot}.",
        }


async def cancel_appointment(appointment_id: int, reason: str = "") -> dict[str, Any]:
    """Cancel an existing appointment."""
    logger.info(f"[TOOL] cancel_appointment: id={appointment_id}")

    async with AsyncSessionLocal() as db:
        appt = await db.get(Appointment, appointment_id)
        if not appt:
            return {"success": False, "message": f"Appointment #{appointment_id} not found."}

        appt.status = AppointmentStatus.CANCELLED
        if reason:
            appt.notes = f"Cancelled: {reason}"
        await db.commit()

        return {
            "success": True,
            "appointment_id": appointment_id,
            "message": f"Appointment #{appointment_id} has been cancelled.",
        }


async def modify_appointment(
    appointment_id: int,
    new_date: str | None = None,
    new_time_slot: str | None = None,
    new_doctor: str | None = None,
) -> dict[str, Any]:
    """Reschedule or modify an existing appointment."""
    logger.info(f"[TOOL] modify_appointment: id={appointment_id}")

    async with AsyncSessionLocal() as db:
        appt = await db.get(Appointment, appointment_id)
        if not appt:
            return {"success": False, "message": f"Appointment #{appointment_id} not found."}

        if new_date:
            appt.appointment_date = new_date
        if new_time_slot:
            appt.time_slot = new_time_slot
        if new_doctor:
            appt.doctor_name = new_doctor
        appt.status = AppointmentStatus.RESCHEDULED

        await db.commit()
        await db.refresh(appt)

        return {
            "success": True,
            "appointment_id": appointment_id,
            "date": appt.appointment_date,
            "time": appt.time_slot,
            "doctor": appt.doctor_name,
            "message": f"Appointment #{appointment_id} has been rescheduled.",
        }


async def retrieve_appointments(phone: str | None = None, email: str | None = None) -> dict[str, Any]:
    """Retrieve all appointments for a patient identified by phone or email."""
    logger.info(f"[TOOL] retrieve_appointments: phone={phone}, email={email}")

    async with AsyncSessionLocal() as db:
        # Find patient
        stmt = select(Patient)
        if phone:
            stmt = stmt.where(Patient.phone == phone)
        elif email:
            stmt = stmt.where(Patient.email == email)
        else:
            return {"success": False, "message": "Please provide phone or email to look up appointments."}

        result = await db.execute(stmt)
        patient = result.scalar_one_or_none()

        if not patient:
            return {"success": False, "message": "No patient found with the provided details."}

        appt_stmt = select(Appointment).where(Appointment.patient_id == patient.id)
        appt_result = await db.execute(appt_stmt)
        appointments = appt_result.scalars().all()

        return {
            "success": True,
            "patient_name": patient.name,
            "appointments": [
                {
                    "id": a.id,
                    "doctor": a.doctor_name,
                    "department": a.department,
                    "date": a.appointment_date,
                    "time": a.time_slot,
                    "status": a.status.value,
                    "notes": a.notes,
                }
                for a in appointments
            ],
            "total": len(appointments),
        }


async def summarize_conversation(messages: list[dict]) -> dict[str, Any]:
    """Summarize a conversation."""
    summary = f"Conversation with {len(messages)} messages covering healthcare assistance topics."
    return {"success": True, "summary": summary, "message_count": len(messages)}


# ─── Helpers ──────────────────────────────────────────────────────────────────

async def _get_or_create_patient(db: AsyncSession, name: str, phone: str) -> Patient:
    result = await db.execute(select(Patient).where(Patient.phone == phone))
    patient = result.scalar_one_or_none()
    if not patient:
        patient = Patient(name=name, phone=phone)
        db.add(patient)
        await db.flush()
    return patient


# ─── Tool Registry (for LangGraph) ────────────────────────────────────────────

TOOL_REGISTRY = {
    "fetch_slots": fetch_slots,
    "book_appointment": book_appointment,
    "cancel_appointment": cancel_appointment,
    "modify_appointment": modify_appointment,
    "retrieve_appointments": retrieve_appointments,
    "summarize_conversation": summarize_conversation,
}
