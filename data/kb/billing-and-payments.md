<!-- meta: {"doc_id": "KB-BILL", "title": "Billing and Payment Options", "section": "Billing", "version": "2026", "date": "2026-02-20", "status": "active"} -->
# Billing and Payment Options

The cashier accepts cash, card and UPI. Each method has a code **BILL-xxx**.

| Method code | Method | Accepted at |
|---|---|---|
| BILL-CASH | Cash | reception and pharmacy |
| BILL-CARD | Credit / debit card | reception and pharmacy |
| BILL-UPI | UPI (GPay, PhonePe, Paytm) | reception and pharmacy |
| BILL-CONV | Convenience fee (30) | applied to card and UPI |

## Invoices and GST

Invoices carry a unique number and the patient's code. Under BILL-CONV a
convenience fee of 30 applies to card and UPI payments; it is waived for cash.
Since 2026 the convenience fee is refunded when a cancellation is made inside
the free window (see POL-CAN-2026).

## Failed payments

A failed or dropped payment raises error **E-103**. The desk can retry the
capture or hold the slot for 15 minutes. A duplicate capture is reversed to
the original method within 5 working days.

## Estimates and packages

Written estimates are given for procedures above 5,000. Preventive packages
(PKG-BASIC, PKG-DIAB, PKG-HEART) are prepaid and can be refunded within 10
days if no sample has been collected.
