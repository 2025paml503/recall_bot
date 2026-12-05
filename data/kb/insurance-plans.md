<!-- meta: {"doc_id": "KB-INS", "title": "Accepted Insurance Plans and Coverage", "section": "Billing", "version": "2026", "date": "2026-02-01", "status": "active"} -->
# Accepted Insurance Plans and Coverage

The clinic works with three cashless plans. Each has a code **INS-xxx**.

| Plan code | Plan name | Consultation cover | Lab cover | Annual cap (INR) |
|---|---|---|---|---|
| INS-BASIC | Essential | 50% of consultation | none | 8,000 |
| INS-SILVER | Standard | 70% of consultation | 50% of labs | 20,000 |
| INS-GOLD | Premium | 100% of consultation | 80% of labs | 50,000 |

## How cashless billing works

Bring the card or the policy number at check-in. The desk verifies the plan
against the code and posts the covered portion to the insurer; the patient
pays only the uncovered balance. A verification failure raises error
**E-102** (insurance expired or not found).

## Coverage notes

* **INS-GOLD** covers a general-medicine consultation (CONS-GEN) in full and
  80% of lab tests including LAB-HBA1C and LAB-LIPID.
* **INS-SILVER** covers 70% of the consultation fee and 50% of labs.
* **INS-BASIC** covers half of the consultation fee and does **not** cover lab
  tests or preventive packages.
* Vaccinations (VAC-FLU, VAC-TT, VAC-HEPB) are covered only by INS-GOLD.

## Exclusions

Cosmetic dermatology, medical certificates (CERT-MED, CERT-FIT) and the
convenience fee (BILL-CONV) are never covered by any plan. Emergency
consultations (see the emergency note, code EMR-24) are billed to the plan
first and to the patient only for the co-pay.
