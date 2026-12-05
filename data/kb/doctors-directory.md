<!-- meta: {"doc_id": "KB-DOC", "title": "Doctors Directory and Specialties", "section": "Clinical", "version": "2026", "date": "2026-01-15", "status": "active"} -->
# Doctors Directory and Specialties

Every doctor has a stable code of the form **DR-nnn**. Quote the code when you
book so that the right diary is opened.

## Consultants

| Doctor code | Name | Specialty | OPD days | OPD time | Fee code |
|---|---|---|---|---|---|
| DR-101 | Dr. A. Mehta | General Medicine | Mon-Sat | 09:00-13:00 | CONS-GEN |
| DR-102 | Dr. R. Iyer | ENT | Mon, Wed, Fri | 10:00-13:00 | CONS-SPL |
| DR-103 | Dr. S. Nair | Dermatology | Tue, Thu | 15:00-18:00 | CONS-SPL |
| DR-104 | Dr. P. Rao | Paediatrics | Mon-Fri | 09:30-12:30 | CONS-PED |
| DR-105 | Dr. K. Bose | Cardiology | Wed, Sat | 11:00-14:00 | CONS-CARD |
| DR-106 | Dr. M. Kulkarni | Orthopaedics | Tue, Thu, Sat | 16:00-19:00 | CONS-SPL |

## Notes

* **DR-101 (Dr. A. Mehta)** runs the busiest general-medicine OPD and is the
  default doctor for a general consultation (CONS-GEN). Book early; morning
  slots fill a week in advance.
* **DR-102 (Dr. R. Iyer)** handles ear, nose and throat problems and is the
  doctor to choose for an ENT consultation.
* **DR-105 (Dr. K. Bose)** accepts only appointments confirmed by the
  cardiology desk because ECG and echo need to be scheduled together.
* Teleconsultations for general medicine are hosted by DR-101; see the
  teleconsultation document (TC-15, TC-30).

## Fallback

If the requested doctor is unavailable (error **E-104**), the desk offers the
next available slot with the same specialty or the soonest teleconsultation.
