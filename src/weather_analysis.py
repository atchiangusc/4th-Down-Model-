"""Does weather affect 4th downs?

Looks at outdoor games 2016-2025 and asks four questions:
  1. Do wind, rain/snow, or cold change how often 4th-down tries convert?
  2. Do coaches go for it more (or less) in bad weather?
  3. How much does weather hurt field goals?
  4. On every play (not just 4th downs), how much does weather hurt passing?

Weather comes from nflverse: one game-time report per game, e.g.
"Rain Temp: 52° F, Humidity: 100%, Wind: W 10 mph". Rain and snow are read
from that text; wind is read from it when the wind column is missing.

Each effect is estimated with a logistic (or linear) regression that controls
for distance and field position, with standard errors clustered by game,
since plays in the same game share the same weather.

Run: python src/weather_analysis.py   (writes outputs/weather_*.csv and .png)"""
import re
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import nflreadpy as nfl

warnings.filterwarnings("ignore")
SEASONS = list(range(2016, 2026))
COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "down", "ydstogo", "yardline_100", "play_type",
        "qb_kneel", "qb_spike", "qb_dropback", "epa", "fourth_down_converted", "desc", "qtr",
        "score_differential", "game_seconds_remaining", "roof", "weather", "temp", "wind",
        "kick_distance", "field_goal_result"]
PRECIP = re.compile(r"rain|shower|drizzle|snow|flurr|sleet|storm|thunder", re.I)
NOT_PRECIP = re.compile(r"chance of|no rain|0% chance", re.I)


def wind_from_text(s):
    if not isinstance(s, str):
        return np.nan
    if re.search(r"wind:\s*calm", s, re.I):
        return 0.0
    m = re.search(r"wind:\s*[A-Za-z\-]*\s*(\d+)", s, re.I)
    return float(m.group(1)) if m else np.nan


def load():
    p = nfl.load_pbp(SEASONS).select(COLS).to_pandas()
    p = p[p.roof.isin(["outdoors", "open"]) & (p.qtr <= 4)].copy()
    p["wind"] = p.wind.fillna(p.weather.map(wind_from_text)).clip(upper=40)
    p["precip"] = (p.weather.fillna("").str.contains(PRECIP)
                   & ~p.weather.fillna("").str.contains(NOT_PRECIP)).astype(int)
    p["cold"] = (p.temp < 35).astype(int)
    p["wind10"] = p.wind / 10                       # effects reported per 10 mph
    p["wind_b"] = pd.cut(p.wind, [-1, 9, 14, 19, 99], labels=["0-9", "10-14", "15-19", "20+"])
    return p[p.wind.notna() & p.temp.notna()]


def effects(model, terms):
    ci = model.conf_int()
    return pd.DataFrame({"coef": model.params[terms], "low": ci.loc[terms, 0], "high": ci.loc[terms, 1],
                         "p_value": model.pvalues[terms]})


def avg_effect(model, df, col, new):
    """Average change in predicted probability (percentage points) if every play had col=new."""
    a = df.copy(); a[col] = new
    return 100 * (model.predict(a) - model.predict(df)).mean()


def main():
    p = load()
    games = p.drop_duplicates("game_id")
    print(f"Outdoor games with weather: {len(games):,}  rain/snow: {games.precip.sum()}  "
          f"wind 15+ mph: {(games.wind >= 15).sum()}  below 35F: {games.cold.sum()}")
    out = []

    # ---- 1. Conversion on 4th-down tries (fakes removed) ----
    fake = p.desc.str.contains(r"\((?:Punt|Field Goal) formation\)", case=False, na=False)
    att = p[(p.down == 4) & p.play_type.isin(["run", "pass"]) & (p.qb_kneel != 1)
            & (p.qb_spike != 1) & ~fake].copy()
    att["converted"] = (att.fourth_down_converted == 1).astype(int)
    att["is_pass"] = (att.play_type == "pass").astype(int)
    att["log_yd"] = np.log1p(att.ydstogo)
    att["yl_cap"] = att.yardline_100.clip(upper=40)
    f = "converted ~ log_yd + is_pass + yl_cap + wind10 * is_pass + precip * is_pass + cold * is_pass"
    m1 = smf.logit(f, att).fit(disp=0, cov_type="cluster", cov_kwds={"groups": att.game_id.astype("category").cat.codes})
    print(f"\n1. 4th-down conversion, {len(att):,} outdoor attempts")
    print(effects(m1, ["wind10", "wind10:is_pass", "precip", "precip:is_pass", "cold", "cold:is_pass"]).round(3))
    runs, passes = att[att.is_pass == 0], att[att.is_pass == 1]
    for name, d in [("runs", runs), ("passes", passes)]:
        e_w = avg_effect(m1, d, "wind10", d.wind10 + 1)
        e_p = avg_effect(m1, d.assign(precip=0), "precip", 1)
        print(f"   {name}: +10 mph wind {e_w:+.1f} pts, rain/snow {e_p:+.1f} pts")
        out += [("4th-down conversion", f"{name}: +10 mph wind", e_w), ("4th-down conversion", f"{name}: rain/snow", e_p)]
    att.groupby(["wind_b", "is_pass"], observed=True).converted.agg(["size", "mean"]).round(3).to_csv(
        "outputs/weather_conversion_by_wind.csv")

    # ---- 2. Do coaches go for it more in bad weather? ----
    fd = p[(p.down == 4) & p.play_type.isin(["run", "pass", "punt", "field_goal"])
           & (p.qb_kneel != 1) & (p.qb_spike != 1)].copy()
    fd["go"] = fd.play_type.isin(["run", "pass"]).astype(int)
    fd["yd_b"] = fd.ydstogo.clip(upper=10)
    fd["yl_b"] = (fd.yardline_100 // 10).clip(upper=9)
    fd["late"] = (fd.game_seconds_remaining < 600).astype(int)
    # Cold games cluster in December/January and in a few cities, so control for
    # time of season (playoff races change aggressiveness) and for the team
    fd["stretch"] = ((fd.week >= 13) | (fd.season_type == "POST")).astype(int)
    f2 = ("go ~ C(yd_b) + C(yl_b) + score_differential * late + season + stretch + C(posteam)"
          " + wind10 + precip + cold")
    m2 = smf.logit(f2, fd).fit(disp=0, cov_type="cluster", cov_kwds={"groups": fd.game_id.astype("category").cat.codes})
    print(f"\n2. Coach go-for-it decision, {len(fd):,} outdoor 4th downs")
    print(effects(m2, ["wind10", "precip", "cold"]).round(3))
    for col, lab, new in [("wind10", "+10 mph wind", fd.wind10 + 1), ("precip", "rain/snow", 1), ("cold", "below 35F", 1)]:
        base = fd if col == "wind10" else fd.assign(**{col: 0})
        e = avg_effect(m2, base, col, new)
        print(f"   {lab}: {e:+.1f} pts in go-for-it rate"); out.append(("Coach go rate", lab, e))

    # ---- 3. Field goals ----
    fg = p[(p.play_type == "field_goal") & p.kick_distance.notna()].copy()
    fg["made"] = (fg.field_goal_result == "made").astype(int)
    f3 = "made ~ kick_distance + I(kick_distance**2) + season + wind10 + precip + cold"
    m3 = smf.logit(f3, fg).fit(disp=0, cov_type="cluster", cov_kwds={"groups": fg.game_id.astype("category").cat.codes})
    print(f"\n3. Field goals, {len(fg):,} outdoor kicks")
    print(effects(m3, ["wind10", "precip", "cold"]).round(3))
    for col, lab, new in [("wind10", "+10 mph wind", fg.wind10 + 1), ("precip", "rain/snow", 1), ("cold", "below 35F", 1)]:
        base = fg.assign(**{col: 0}) if col != "wind10" else fg
        e = avg_effect(m3, base, col, new)
        print(f"   {lab}: {e:+.1f} pts make rate"); out.append(("Field goal make rate", lab, e))
    fg["dist_b"] = pd.cut(fg.kick_distance, [0, 29, 39, 49, 70], labels=["<30", "30-39", "40-49", "50+"])
    fgt = fg.assign(cond=np.where(fg.wind >= 15, "Wind 15+ mph", np.where(fg.wind < 10, "Calm (under 10)", "mid"))) \
        .query("cond != 'mid'").groupby(["dist_b", "cond"], observed=True).made.agg(["size", "mean"]).reset_index()
    fgt.to_csv("outputs/weather_fg_by_wind.csv", index=False)

    # ---- 4. All plays: passing and rushing efficiency ----
    pl = p[p.play_type.isin(["run", "pass"]) & p.epa.notna() & (p.qb_kneel != 1) & (p.qb_spike != 1)].copy()
    pl["is_pass"] = (pl.qb_dropback == 1).astype(int)
    print(f"\n4. EPA per play on all {len(pl):,} outdoor runs and passes")
    for ip, lab in [(1, "dropbacks"), (0, "runs")]:
        d = pl[pl.is_pass == ip].dropna(subset=["epa", "down", "ydstogo", "yardline_100"])
        m4 = smf.ols("epa ~ wind10 + precip + cold + C(down) + ydstogo + yardline_100", d).fit(
            cov_type="cluster", cov_kwds={"groups": d.game_id.astype("category").cat.codes})
        print(f"   {lab}:"); print(effects(m4, ["wind10", "precip", "cold"]).round(4).to_string())
        out += [(f"EPA per {lab[:-1]}", "+10 mph wind", m4.params["wind10"]),
                (f"EPA per {lab[:-1]}", "rain/snow", m4.params["precip"])]

    pd.DataFrame(out, columns=["outcome", "condition", "effect"]).round(3).to_csv(
        "outputs/weather_effects.csv", index=False)
    charts(att, fgt)


def charts(att, fgt):
    BLUE, AQUA, INK2, GRID, SURF = "#2a78d6", "#1baf7a", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
    pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")

    # 4th-down conversion by wind, runs vs passes (short yardage keeps distance comparable)
    s = att[att.ydstogo <= 3]
    g = s.groupby(["wind_b", "is_pass"], observed=True).converted.agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for ip, col, name, ls in [(0, BLUE, "Run", "-"), (1, AQUA, "Pass", "--")]:
        r = g[g.is_pass == ip]
        ax.plot(range(len(r)), r["mean"], color=col, lw=2, ls=ls, marker="o", ms=8, mec=SURF, mew=2, label=name)
        for i, (v, n) in enumerate(zip(r["mean"], r["size"])):
            ax.text(i, v + 0.025, f"n={n}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(4)); ax.set_xticklabels(["0-9", "10-14", "15-19", "20+"])
    ax.set_xlabel("Wind (mph)"); ax.set_ylabel("Conversion rate"); ax.yaxis.set_major_formatter(pct)
    ax.set_ylim(0.3, 0.9); ax.legend(frameon=False, loc="lower left")
    ax.set_title("4th & 1-3: wind barely moves conversion rates", loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig("outputs/weather_conversion.png", dpi=160); plt.close(fig)

    # Field goals: calm vs windy by distance
    fig, ax = plt.subplots(figsize=(7, 4.2))
    order = ["<30", "30-39", "40-49", "50+"]
    w = 0.38
    for j, (cond, col) in enumerate([("Calm (under 10)", "#86b6ef"), ("Wind 15+ mph", BLUE)]):
        r = fgt[fgt.cond == cond].set_index("dist_b").reindex(order)
        xs = np.arange(4) + (j - 0.5) * (w + 0.02)
        ax.bar(xs, r["mean"], width=w, color=col, label=cond)
        for x, v in zip(xs, r["mean"]):
            ax.text(x, v + 0.01, f"{v:.0%}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(range(4)); ax.set_xticklabels([o + " yds" for o in order])
    ax.yaxis.set_major_formatter(pct); ax.set_ylim(0, 1.08); ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="x", visible=False); ax.set_ylabel("Field goal make rate")
    ax.set_title("Wind costs field goals less than you might think", loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig("outputs/weather_field_goals.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
