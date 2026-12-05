<!-- meta: {"doc_id": "KB-ERR", "title": "Error Codes and How the Desk Resolves Them", "section": "Operations", "version": "2026", "date": "2026-03-05", "status": "active"} -->
# Error Codes and How the Desk Resolves Them

The diary and billing tools return short error codes **E-nnn**. The desk reads
the code, explains it plainly and offers a fix. It never hides the code.

| Error code | Meaning | Resolution |
|---|---|---|
| E-101 | Slot already taken | offer the next slot (SLOT-PM or SLOT-EVE) |
| E-102 | Insurance expired or unknown | ask for the policy number again or bill as self-pay |
| E-103 | Payment failed | retry the capture or hold the slot 15 minutes |
| E-104 | Doctor unavailable | offer the same specialty with another DR-nnn or a TC-30 slot |
| E-105 | Duplicate booking | show the existing booking reference APT-nnnn |

## Reporting

Every one of these errors is written to the operations log with the timestamp
and the booking reference. A repeated E-103 (three in a day for one patient)
is escalated to the billing supervisor under GR-02.

## Tone

When an error happens the desk apologises briefly, states the code, and gives
the fix; it does not blame the patient. This is a grounded behaviour: the desk
answers only from the diary tool and the knowledge base, never from guesses.
