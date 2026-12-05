<!-- meta: {"doc_id": "KB-BOOK", "title": "How to Book, Reschedule and Confirm an Appointment", "section": "Appointments", "version": "2026", "date": "2026-03-01", "status": "active"} -->
# How to Book, Reschedule and Confirm an Appointment

## Booking

The appointment desk books in three steps: choose a doctor (DR-nnn), choose a
slot (SLOT-AM, SLOT-PM or SLOT-EVE) and confirm. A booking is **only written to
the diary after the patient confirms** with a clear "yes". The desk never
writes a slot before confirmation, because a silent write wastes a slot and is
hard to reverse.

## Slot codes

| Slot code | Window |
|---|---|
| SLOT-AM | 09:00-13:00 |
| SLOT-PM | 13:00-16:00 |
| SLOT-EVE | 16:00-19:00 |

## Confirmation step

When the patient agrees to a slot the desk reads back the doctor, the date, the
time and the fee, and asks "Shall I confirm this booking?" Only a "yes" leads
to the database write. Anything else re-opens the choice.

## Rescheduling and cancelling

Reschedule or cancel subject to the current policy (POL-CAN-2026). The desk
asks for the booking reference (the format is APT-nnnn) before changing
anything.

## Common errors

The diary tool can return **E-101** (slot already taken), **E-104** (doctor
unavailable) or **E-105** (duplicate booking). On any error the desk offers an
alternative slot rather than retrying blindly.
