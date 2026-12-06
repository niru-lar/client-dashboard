"""
Generate a fully synthetic dataset for five fictional law-firm key clients.

Nothing here comes from a real firm: client names, partners, rates and
volumes are invented, and random noise is seeded so the output is reproducible.

Outputs (in ../data):
    clients.csv        - client master: sector, relationship partner, payment terms
    rate_log.csv       - standard vs agreed hourly rates by client and grade
    matters.csv        - matters with fee arrangement and budget
    monthly_wip.csv    - hours and WIP value recorded per matter, month and grade
    bills.csv          - invoices raised, with write-downs
    payments.csv       - cash received against invoices
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MONTHS = pd.period_range("2025-12", "2026-11", freq="M")

GRADES = ["Partner", "Counsel", "Senior Associate", "Associate", "Trainee"]
STANDARD_RATES = {  # firm standard hourly rates, GBP
    "Partner": 1350, "Counsel": 1100, "Senior Associate": 950,
    "Associate": 750, "Trainee": 450,
}
GRADE_MIX = np.array([0.12, 0.10, 0.23, 0.35, 0.20])  # share of hours by grade

# behaviour knobs make each client tell a different story
CLIENTS = pd.DataFrame([
    # id, name, sector, partner, discount, terms, billing_lag, pay_lag, writeoff, freeze
    ["C01", "Northwind Energy plc", "Energy", "A. Patel", 0.10, 30, 2, 35, 0.03, False],
    ["C02", "Helix Pharmaceuticals", "Life Sciences", "J. Morgan", 0.15, 45, 2, 50, 0.06, False],
    ["C03", "Aurora Banking Group", "Financial Services", "S. Okafor", 0.20, 60, 3, 95, 0.09, True],
    ["C04", "Kestrel Logistics", "Transport", "R. Chen", 0.08, 30, 1, 28, 0.02, False],
    ["C05", "Meridian Telecom", "TMT", "L. Fischer", 0.12, 45, 4, 70, 0.12, False],
], columns=["client_id", "client_name", "sector", "relationship_partner",
            "headline_discount", "payment_terms_days", "billing_lag_months",
            "avg_days_to_pay", "typical_writeoff", "rate_freeze"])

PRACTICES = ["Corporate", "Disputes", "Finance", "Regulatory", "Employment", "Tax"]
FEE_TYPES = ["Hourly", "Capped", "Fixed"]


def build_rate_log() -> pd.DataFrame:
    rows = []
    for c in CLIENTS.itertuples():
        for g in GRADES:
            # partner rates usually take the deepest discount
            extra = 0.03 if g == "Partner" else RNG.uniform(-0.02, 0.02)
            disc = round(min(max(c.headline_discount + extra, 0), 0.35), 3)
            std = STANDARD_RATES[g]
            rows.append({
                "client_id": c.client_id, "grade": g,
                "standard_rate": std,
                "agreed_rate": round(std * (1 - disc), 0),
                "discount_pct": disc,
                "effective_from": "2025-05-01",
                "expires": "2027-04-30" if not c.rate_freeze else "2028-04-30",
                "rate_freeze": c.rate_freeze,
                "approved_by": "Pricing Committee" if disc >= 0.15 else "Relationship Partner",
            })
    return pd.DataFrame(rows)


def build_matters() -> pd.DataFrame:
    rows, n = [], 1
    for c in CLIENTS.itertuples():
        for _ in range(RNG.integers(9, 13)):
            fee_type = RNG.choice(FEE_TYPES, p=[0.6, 0.25, 0.15])
            # some matters were already running when the year started
            open_month = MONTHS[0] + int(RNG.integers(-5, 11))
            budget_hours = int(RNG.integers(150, 1200))
            duration = int(RNG.integers(4, 10))
            end_month = open_month + duration - 1
            rows.append({
                "matter_id": f"M{n:03d}", "client_id": c.client_id,
                "practice": RNG.choice(PRACTICES), "fee_type": fee_type,
                "open_month": str(open_month),
                "planned_end_month": str(end_month),
                "status": "Closed" if end_month <= MONTHS[-1] else "Open",
                "budget_hours": budget_hours,
                # some matters run hot; capped/fixed ones hurt most when they do
                "overrun_factor": round(float(RNG.lognormal(0.05, 0.25)), 2),
            })
            n += 1
    return pd.DataFrame(rows)


def build_wip(matters: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rate_lookup = rates.set_index(["client_id", "grade"])
    for m in matters.itertuples():
        start = (pd.Period(m.open_month, "M") - MONTHS[0]).n
        duration = (pd.Period(m.planned_end_month, "M") - pd.Period(m.open_month, "M")).n + 1
        total_hours = m.budget_hours * m.overrun_factor
        # hump-shaped profile of effort across the matter's life
        profile = np.sin(np.linspace(0.3, np.pi - 0.3, duration))
        profile /= profile.sum()
        for i, share in enumerate(profile):
            if start + i < 0:
                continue
            if start + i >= len(MONTHS):
                break
            month = MONTHS[start + i]
            hours_month = total_hours * share * RNG.uniform(0.85, 1.15)
            for g, gshare in zip(GRADES, GRADE_MIX):
                h = round(hours_month * gshare, 1)
                if h <= 0:
                    continue
                r = rate_lookup.loc[(m.client_id, g)]
                rows.append({
                    "matter_id": m.matter_id, "client_id": m.client_id,
                    "month": str(month), "grade": g, "hours": h,
                    "value_standard": round(h * r.standard_rate, 2),
                    "value_agreed": round(h * r.agreed_rate, 2),
                })
    return pd.DataFrame(rows)


def build_bills_and_payments(wip: pd.DataFrame, matters: pd.DataFrame):
    client_cfg = CLIENTS.set_index("client_id")
    fee = matters.set_index("matter_id")
    monthly = (wip.groupby(["matter_id", "client_id", "month"], as_index=False)
                  [["value_standard", "value_agreed"]].sum())
    bills, payments, n = [], [], 1
    last_day = MONTHS[-1].end_time.normalize()

    for row in monthly.itertuples():
        cfg = client_cfg.loc[row.client_id]
        bill_period = pd.Period(row.month, "M") + int(cfg.billing_lag_months)
        if bill_period > MONTHS[-1]:
            continue  # still sitting in unbilled WIP at year end
        writeoff = cfg.typical_writeoff * RNG.uniform(0.5, 1.5)
        if fee.loc[row.matter_id, "fee_type"] != "Hourly":
            # caps and fixed fees bite harder when the matter overruns
            writeoff += max(fee.loc[row.matter_id, "overrun_factor"] - 1, 0) * 0.5
        writeoff = min(writeoff, 0.45)
        billed = round(row.value_agreed * (1 - writeoff), 2)
        bill_date = bill_period.start_time + pd.Timedelta(days=int(RNG.integers(5, 25)))
        bill_id = f"B{n:04d}"
        bills.append({
            "bill_id": bill_id, "matter_id": row.matter_id, "client_id": row.client_id,
            "wip_month": row.month, "bill_date": bill_date.date(),
            "wip_value_standard": row.value_standard,
            "wip_value_agreed": row.value_agreed, "billed_amount": billed,
        })
        days_to_pay = max(int(RNG.normal(cfg.avg_days_to_pay, cfg.avg_days_to_pay * 0.25)), 5)
        pay_date = bill_date + pd.Timedelta(days=days_to_pay)
        if pay_date <= last_day:
            payments.append({"bill_id": bill_id, "client_id": row.client_id,
                             "payment_date": pay_date.date(), "amount": billed})
        n += 1
    return pd.DataFrame(bills), pd.DataFrame(payments)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rates = build_rate_log()
    matters = build_matters()
    wip = build_wip(matters, rates)
    bills, payments = build_bills_and_payments(wip, matters)

    CLIENTS.drop(columns=["headline_discount", "billing_lag_months", "avg_days_to_pay",
                          "typical_writeoff", "rate_freeze"]).to_csv(DATA_DIR / "clients.csv", index=False)
    rates.to_csv(DATA_DIR / "rate_log.csv", index=False)
    matters.drop(columns=["overrun_factor"]).to_csv(DATA_DIR / "matters.csv", index=False)
    wip.to_csv(DATA_DIR / "monthly_wip.csv", index=False)
    bills.to_csv(DATA_DIR / "bills.csv", index=False)
    payments.to_csv(DATA_DIR / "payments.csv", index=False)
    print(f"matters={len(matters)} wip_rows={len(wip)} bills={len(bills)} payments={len(payments)}")


if __name__ == "__main__":
    main()
