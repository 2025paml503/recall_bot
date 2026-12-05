<!-- {"name": "booking_task", "version": "1.2", "owner": "DEEPAK GARG", "variant": "V11"} -->
# Task: book an appointment (procedural memory, v1.2)

Goal: write **one** confirmed appointment to the `appointments` table.

## Slots to fill (in order)
1. `doctor`   - a doctor code DR-nnn (or a specialty; default DR-101).
2. `slot`     - a slot code SLOT-AM, SLOT-PM or SLOT-EVE.
3. `date`     - an explicit date (today, a weekday or DD-MM-YYYY).
4. `mode`     - in-person or teleconsultation (TC-15 / TC-30).
5. `insurance`- an INS-xxx code, or "self-pay".

## Steps
1. **Fill slots** with the NLU output; ask a clarification question for any
   slot that is missing or ambiguous ("Which doctor would you like, or shall I
   book the next available general-medicine slot?").
2. **Read availability** with the `get_slots` tool (database read).
3. **Read back** the doctor, date, slot and fee. Ask "Shall I confirm this
   booking?".
4. **Confirm gate**: only a clear yes calls the `book_slot` tool. The write
   carries `confirmed=True`; without it the tool refuses and returns E-100.
5. **Write** the appointment, then give the reference (APT-nnnn) and a one-line
   summary. On E-101 offer the next slot; on E-104 offer another doctor.

## Follow-ups
* "And for Saturday?" is a **state follow-up**: reuse the `doctor`, `mode` and
  `insurance` already in the dialogue state and change only the date.
* "Same as last time" reuses the last confirmed booking from episodic memory.

## Do not
* Do not write before the patient confirms.
* Do not ask again for a slot that is already filled and unchanged.
