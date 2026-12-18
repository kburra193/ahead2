# Data dictionary

One row per customer. All features are measured as of `ObservationDate`.

| Field | Type | Definition |
|---|---|---|
| CustomerID | text | `CUST-1xxxxx` training, `CUST-2xxxxx` scoring |
| ObservationDate | date | Training 2024-01-01 to 2026-08-31; scoring 2026-12-01 |
| Industry | category | Seven industries |
| Segment | category | SMB, Mid-Market, Enterprise |
| Region | category | North America, EMEA, APAC, LATAM |
| TenureMonths | int | 1 to 144 |
| AnnualRecurringRevenue | float | USD, 3,000 to 2,500,000, depends on segment |
| ProductUsageRate | float | 0 to 1, share of licensed capability used |
| ActiveUsers | int | 1 or more, scales with ARR and usage |
| SupportTickets90Days | int | Tickets in the prior 90 days |
| CriticalTickets | int | SEV1 and SEV2 tickets in the prior 90 days |
| CSAT | float | 1.0 to 5.0 |
| NPS | int | Account score, -100 to 100 |
| PaymentDelayDays | int | 0 to 120, as of the observation date |
| DaysUntilRenewal | int | 1 to 365 |
| UsageTrend90Days | float | Relative usage change over the prior 90 days; -0.20 means down 20% |
| Churned | 0 or 1 | **Training only.** Churned in the 90 days after ObservationDate |

## How the label is simulated

A churn probability is built from the observed features (renewal proximity,
usage level and trend, critical tickets, CSAT, NPS, payment delay, tenure and
segment), plus unobserved random noise. The label is a random draw from that
probability, calibrated to about 19% churn.

A hidden account-health factor correlates usage, support and sentiment. It is
not written to the files. Industry and region have no effect on churn.

Simplification: customers more than 90 days from renewal can still churn
(early termination), at a lower rate.
