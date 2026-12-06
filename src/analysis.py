"""
Key client financial health analysis.

Reads the synthetic data in ../data and produces, as at the reporting date:
    outputs/client_scorecard.csv   - one row per client with the core KPIs
    outputs/lockup_trend.csv       - month-end lock-up days per client
    outputs/aged_debt.csv          - debtors by age bucket
    outputs/matter_overruns.csv    - matters running over budget
    outputs/charts/*.png           - charts used in the README
    outputs/insights.md            - auto-written summary of what needs action

KPI definitions (simplified, but in line with common law-firm practice):
    Unbilled WIP      value of recorded time at agreed rates not yet billed
    Debtors           billed but not yet paid
    WIP days          unbilled WIP / average daily fee value recorded (trailing 12m)
    Debtor days       debtors      / average daily fee value recorded (trailing 12m)
    Lock-up days      WIP days + debtor days
    Rate realisation  agreed-rate value / standard-rate value   (cost of discounts)
    Billing realisation  billed / agreed-rate value            (cost of write-offs)
    Overall realisation  billed / standard-rate value
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
CHARTS = OUT / "charts"
REPORT_DATE = pd.Timestamp("2026-11-30")
LOCKUP_TARGET = 120  # days; an illustrative firm target

# Colour: one fixed categorical hue per client (never re-ordered), blue ramp for magnitude
CLIENT_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load():
    d = {n: pd.read_csv(DATA / f"{n}.csv") for n in
         ["clients", "rate_log", "matters", "monthly_wip", "bills", "payments"]}
    d["bills"]["bill_date"] = pd.to_datetime(d["bills"]["bill_date"])
    d["payments"]["payment_date"] = pd.to_datetime(d["payments"]["payment_date"])
    return d


def snapshot(d, as_at: pd.Timestamp) -> pd.DataFrame:
    """WIP, debtors, trailing billings and lock-up for every client at a date."""
    wip, bills, pays = d["monthly_wip"], d["bills"], d["payments"]
    month_end = (pd.PeriodIndex(wip["month"], freq="M").to_timestamp(how="end")
                 .normalize())
    recorded = wip[month_end <= as_at]
    rec = (recorded.groupby(["matter_id", "client_id", "month"], as_index=False)
           ["value_agreed"].sum())
    billed_keys = bills.loc[bills["bill_date"] <= as_at, ["matter_id", "wip_month"]]
    rec = rec.merge(billed_keys, left_on=["matter_id", "month"],
                    right_on=["matter_id", "wip_month"], how="left", indicator=True)
    unbilled = rec[rec["_merge"] == "left_only"].groupby("client_id")["value_agreed"].sum()

    issued = bills[bills["bill_date"] <= as_at]
    paid_ids = pays.loc[pays["payment_date"] <= as_at, "bill_id"]
    debtors = issued[~issued["bill_id"].isin(paid_ids)].groupby("client_id")["billed_amount"].sum()
    # denominator: average daily fee value recorded (agreed rates) over the trailing year
    window = recorded[month_end[month_end <= as_at] > as_at - pd.Timedelta(days=365)]
    days_in_window = min(365, (as_at - pd.Timestamp("2025-12-01")).days + 1)
    daily_billing = window.groupby("client_id")["value_agreed"].sum() / days_in_window

    s = pd.DataFrame({"unbilled_wip": unbilled, "debtors": debtors,
                      "daily_billing": daily_billing}).fillna(0)
    s["wip_days"] = s["unbilled_wip"] / s["daily_billing"]
    s["debtor_days"] = s["debtors"] / s["daily_billing"]
    s["lockup_days"] = s["wip_days"] + s["debtor_days"]
    return s


def scorecard(d) -> pd.DataFrame:
    wip, bills, rates, matters = d["monthly_wip"], d["bills"], d["rate_log"], d["matters"]
    s = snapshot(d, REPORT_DATE)

    worked = wip.groupby("client_id")[["hours", "value_standard", "value_agreed"]].sum()
    billed = bills.groupby("client_id")[["wip_value_standard", "wip_value_agreed",
                                         "billed_amount"]].sum()

    actual_hours = wip.groupby("matter_id")["hours"].sum().rename("actual_hours")
    m = matters.join(actual_hours, on="matter_id")
    # only judge matters whose whole life sits inside the data window
    complete = m[(m["status"] == "Closed") & (m["open_month"] >= "2025-12")].copy()
    complete["variance_pct"] = complete["actual_hours"] / complete["budget_hours"] - 1
    over = complete[complete["variance_pct"] > 0.10]

    sc = d["clients"].set_index("client_id").join(s)
    sc["fees_billed_12m"] = billed["billed_amount"]
    sc["hours_12m"] = worked["hours"]
    sc["rate_realisation"] = worked["value_agreed"] / worked["value_standard"]
    sc["billing_realisation"] = billed["billed_amount"] / billed["wip_value_agreed"]
    sc["overall_realisation"] = billed["billed_amount"] / billed["wip_value_standard"]
    sc["discount_given_gbp"] = worked["value_standard"] - worked["value_agreed"]
    sc["writeoffs_gbp"] = billed["wip_value_agreed"] - billed["billed_amount"]
    sc["matters"] = matters.groupby("client_id").size()
    sc["closed_matters_reviewed"] = complete.groupby("client_id").size()
    sc["matters_over_budget"] = over.groupby("client_id").size()
    sc["rate_freeze"] = rates.groupby("client_id")["rate_freeze"].first()
    sc = sc.fillna({"matters_over_budget": 0, "closed_matters_reviewed": 0})

    over_out = over.merge(d["clients"][["client_id", "client_name"]], on="client_id")
    over_out = over_out.sort_values("variance_pct", ascending=False)
    return sc, over_out


def lockup_trend(d) -> pd.DataFrame:
    month_ends = pd.date_range("2026-03-31", REPORT_DATE, freq="ME")
    rows = []
    for me in month_ends:
        s = snapshot(d, me)
        for cid, r in s.iterrows():
            rows.append({"month_end": me.date(), "client_id": cid,
                         "lockup_days": round(r["lockup_days"], 1)})
    return pd.DataFrame(rows)


def aged_debt(d) -> pd.DataFrame:
    bills, pays = d["bills"], d["payments"]
    paid = pays.loc[pays["payment_date"] <= REPORT_DATE, "bill_id"]
    open_bills = bills[(bills["bill_date"] <= REPORT_DATE) & ~bills["bill_id"].isin(paid)].copy()
    age = (REPORT_DATE - open_bills["bill_date"]).dt.days
    open_bills["bucket"] = pd.cut(age, [-1, 30, 60, 90, 10_000],
                                  labels=["0-30", "31-60", "61-90", "90+"])
    return (open_bills.pivot_table(index="client_id", columns="bucket",
                                   values="billed_amount", aggfunc="sum",
                                   observed=False).fillna(0))


# ---------- charts ----------

def _style(ax, title, subtitle=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT, pad=18)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_2)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def short_name(name):
    return name.replace(" plc", "").replace(" Group", "")


def chart_lockup(sc, ax):
    order = sc.sort_values("lockup_days")
    names = [short_name(n) for n in order["client_name"]]
    ax.barh(names, order["wip_days"], color=BLUE_RAMP[0], height=0.55,
            label="WIP days", edgecolor="white", linewidth=2)
    ax.barh(names, order["debtor_days"], left=order["wip_days"], color=BLUE_RAMP[2],
            height=0.55, label="Debtor days", edgecolor="white", linewidth=2)
    ax.axvline(LOCKUP_TARGET, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(LOCKUP_TARGET, len(order) - 0.45, f" target {LOCKUP_TARGET}d",
            fontsize=8, color=TEXT_2, va="bottom")
    for i, v in enumerate(order["lockup_days"]):
        ax.text(v + 3, i, f"{v:.0f}d", va="center", fontsize=9, color=TEXT)
    _style(ax, "Lock-up days by client", "WIP days + debtor days, 30 Nov 2026")
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def chart_realisation(sc, ax):
    order = sc.sort_values("overall_realisation")
    names = [short_name(n) for n in order["client_name"]]
    disc = 1 - order["rate_realisation"]
    wo = order["rate_realisation"] - order["overall_realisation"]
    ax.barh(names, order["overall_realisation"] * 100, color=BLUE_RAMP[2], height=0.55,
            label="Billed", edgecolor="white", linewidth=2)
    ax.barh(names, wo * 100, left=order["overall_realisation"] * 100, color=BLUE_RAMP[0],
            height=0.55, label="Lost to write-offs", edgecolor="white", linewidth=2)
    ax.barh(names, disc * 100, left=order["rate_realisation"] * 100, color="#d9d9d9",
            height=0.55, label="Lost to rate discounts", edgecolor="white", linewidth=2)
    for i, v in enumerate(order["overall_realisation"]):
        ax.text(v * 100 - 2, i, f"{v:.0%}", va="center", ha="right", fontsize=9, color="white")
    ax.set_xlim(0, 100)
    _style(ax, "Where each £100 of standard value goes", "Overall realisation, last 12 months")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)


def chart_trend(trend, sc, ax):
    ends = {}
    for (cid, colour) in zip(sc.index, CLIENT_COLOURS):
        t = trend[trend["client_id"] == cid]
        x = pd.to_datetime(t["month_end"])
        ax.plot(x, t["lockup_days"], color=colour, linewidth=2,
                label=short_name(sc.loc[cid, "client_name"]))
        ends[cid] = t["lockup_days"].iloc[-1]
    # direct labels at line ends, nudged apart so they never collide
    placed, min_gap = [], 13
    for cid, y in sorted(ends.items(), key=lambda kv: kv[1]):
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.text(x.iloc[-1] + pd.Timedelta(days=5), y, short_name(sc.loc[cid, "client_name"]),
                fontsize=8, color=TEXT, va="center")
    ax.axhline(LOCKUP_TARGET, color=TEXT_2, linestyle="--", linewidth=1)
    _style(ax, "Lock-up trend", "Month-end lock-up days")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%b") for d in x])
    ax.set_xlim(right=x.iloc[-1] + pd.Timedelta(days=70))
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_ylim(0, max(ends.values()) * 1.35 if max(ends.values()) > trend["lockup_days"].max() * 0.9
                else trend["lockup_days"].max() * 1.25)


def chart_aged(aged, sc, ax):
    aged = aged.loc[aged.sum(axis=1).sort_values().index]
    names = [short_name(sc.loc[c, "client_name"]) for c in aged.index]
    left = pd.Series(0.0, index=aged.index)
    for bucket, colour in zip(aged.columns, BLUE_RAMP):
        ax.barh(names, aged[bucket] / 1000, left=left / 1000, color=colour, height=0.55,
                label=f"{bucket} days", edgecolor="white", linewidth=2)
        left += aged[bucket]
    _style(ax, "Aged debt (£k)", "Unpaid invoices by age, 30 Nov 2026")
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def build_charts(sc, trend, aged):
    CHARTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=130)
    chart_lockup(sc, axes[0, 0])
    chart_realisation(sc, axes[0, 1])
    chart_trend(trend, sc, axes[1, 0])
    chart_aged(aged, sc, axes[1, 1])
    fig.suptitle("Key Client Financial Health  ·  synthetic data", x=0.02, ha="left",
                 fontsize=15, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3, w_pad=3)
    fig.savefig(CHARTS / "dashboard.png", facecolor="white")
    plt.close(fig)

    for fn, name in [(chart_lockup, "lockup"), (chart_realisation, "realisation"),
                     (chart_aged, "aged_debt")]:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
        fn(sc, ax) if fn is not chart_aged else fn(aged, sc, ax)
        fig.tight_layout()
        fig.savefig(CHARTS / f"{name}.png", facecolor="white")
        plt.close(fig)


# ---------- insights ----------

def write_insights(sc, aged, overruns):
    gbp = lambda v: f"£{v/1000:,.0f}k"
    lines = ["# Key client insights (synthetic data, as at 30 Nov 2026)", ""]
    worst = sc.sort_values("lockup_days", ascending=False)
    lines.append("## Lock-up")
    for cid, r in worst.iterrows():
        flag = "above target" if r.lockup_days > LOCKUP_TARGET else "within target"
        lines.append(f"- **{r.client_name}**: {r.lockup_days:.0f} days "
                     f"({r.wip_days:.0f} WIP + {r.debtor_days:.0f} debtor), {flag}.")
    lines += ["", "## Realisation"]
    for cid, r in sc.sort_values("overall_realisation").iterrows():
        lines.append(f"- **{r.client_name}**: {r.overall_realisation:.0%} overall "
                     f"({gbp(r.discount_given_gbp)} given in discounts, "
                     f"{gbp(r.writeoffs_gbp)} written off).")
    lines += ["", "## Debt over 90 days"]
    for cid, v in aged["90+"].sort_values(ascending=False).items():
        if v > 0:
            lines.append(f"- **{sc.loc[cid, 'client_name']}**: {gbp(v)}")
    lines += ["", "## Closed matters more than 10% over budget hours"]
    for r in overruns.head(8).itertuples():
        lines.append(f"- {r.matter_id} ({r.client_name}, {r.practice}, {r.fee_type}): "
                     f"{r.variance_pct:+.0%}")
    lines += ["", "## Suggested actions",
              "- Prioritise collections on clients with the largest 90+ day debt.",
              "- Review billing frequency on clients with high WIP days.",
              "- Re-scope or renegotiate capped and fixed-fee matters running over budget.",
              "- Revisit rate freezes and deep discounts at the next rate review."]
    (OUT / "insights.md").write_text("\n".join(lines) + "\n")


def main():
    d = load()
    sc, overruns = scorecard(d)
    trend = lockup_trend(d)
    aged = aged_debt(d)
    OUT.mkdir(exist_ok=True)
    sc.round(3).to_csv(OUT / "client_scorecard.csv")
    trend.to_csv(OUT / "lockup_trend.csv", index=False)
    aged.round(0).to_csv(OUT / "aged_debt.csv")
    overruns.round(3).to_csv(OUT / "matter_overruns.csv", index=False)
    build_charts(sc, trend, aged)
    write_insights(sc, aged, overruns)
    print(sc[["client_name", "lockup_days", "overall_realisation", "matters_over_budget"]]
          .round(2).to_string())


if __name__ == "__main__":
    main()
