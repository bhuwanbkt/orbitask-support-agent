---
doc_id: billing-and-payments
title: Billing and Payments
category: billing
tiers: [free, pro, enterprise]
version: "3.2"
effective_date: 2026-07-01
status: current
---

# Billing and Payments

This policy explains how Orbitask bills subscriptions, which payment methods are accepted, and what happens when a payment fails.

## Who can manage billing

Only workspace members with the **Owner** or **Billing Admin** role can view invoices, change payment methods, change plans, or cancel a subscription. Billing settings are under **Settings > Billing**.

## Billing cycles
<!-- tiers: pro -->

- Pro subscriptions are billed **in advance**, either monthly or annually, starting on the date the subscription is purchased.
- Seats added during a billing period are charged immediately on a prorated basis for the remainder of the period.
- Renewals are charged automatically on the renewal date unless auto-renewal has been turned off.
- Annual Pro customers receive a renewal reminder email 30 days before the renewal date.

## Accepted payment methods

| Method | Free | Pro | Enterprise |
|---|---|---|---|
| Credit or debit card (Visa, Mastercard, American Express, Discover) | — | Yes | Yes |
| Invoice with net-30 payment terms | — | Annual plans of $3,000 or more | Yes (standard) |
| ACH bank transfer or wire | — | Annual invoiced plans only | Yes |

Orbitask does not store full card numbers. Card details are handled by our payment processor.

## Currencies and taxes

- Customers can be billed in USD, EUR, or GBP. The currency is set at first purchase and cannot be changed during a subscription term.
- Sales tax, VAT, or GST is added where required by law and shown on every invoice.
- Tax-exempt customers can upload an exemption certificate under **Settings > Billing > Tax**. Exemptions apply to invoices issued after the certificate is approved and are not applied retroactively.

## Invoices and receipts

- All invoices and receipts are available under **Settings > Billing > Invoices**.
- Invoice numbers use the format `INV-YYYY-NNNNNN`.
- To change the company name, address, or VAT ID on an invoice, update the billing details and request a reissue. Invoices issued within the last 12 months can be reissued.
- Billing emails go to the billing contact email, which Owners and Billing Admins can change at any time.

## Failed payments
<!-- tiers: pro -->

If a Pro renewal payment fails, Orbitask follows this schedule:

| Day after failed charge | What happens |
|---|---|
| Day 1, 3, and 7 | Payment is retried automatically. The Owner and billing contact are emailed after each failure. |
| Day 10 | A "Payment past due" banner is shown to all Owners and Billing Admins. |
| Day 14 | The workspace becomes **read-only**. Members can view and export data but cannot create or edit content. |
| Day 30 | The workspace is **downgraded to Free**. No data is deleted; projects over the Free limit are archived. |

Paying the outstanding balance at any point before day 30 immediately restores full Pro access. After a downgrade, the customer must purchase Pro again; the outstanding balance from the failed renewal is waived.

## Enterprise invoicing
<!-- tiers: enterprise -->

- Enterprise subscriptions are invoiced annually in advance with net-30 payment terms, unless the Order Form says otherwise.
- Late payments may incur interest of 1% per month on the overdue amount.
- Overdue accounts may be suspended. See Enterprise Contract Terms for the suspension process and notice periods.

## Duplicate or incorrect charges

- Report duplicate or incorrect charges within **60 days** of the charge.
- A verified duplicate charge, or a charge for a renewal that was cancelled before the renewal date, is refunded **in full**, regardless of the standard refund window.
- Pricing disputes on Enterprise invoices are handled by the billing team and the customer's CSM.

## Chargebacks

Please contact support before opening a chargeback with your bank. While a chargeback is open, paid features on the workspace are suspended, and the account is not eligible for refunds until the dispute is resolved.
