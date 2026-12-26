"""Build ODI match states from Cricsheet Original CSV. No model or ranking writes."""
from collections import Counter, defaultdict
import csv
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BOWLER_OUTS = {"caught", "caught and bowled", "bowled", "lbw", "stumped", "hit wicket"}
OTHER_OUTS = {"run out", "obstructing the field", "timed out", "retired out"}


def over_balls(value, per_over=6):
    whole, _, part = value.partition(".")
    part = int(part or 0)
    if not 0 <= part < per_over:
        raise ValueError(f"Invalid overs notation {value}")
    return int(whole) * per_over + part


def read_match(path, world_cup):
    info = defaultdict(list)
    registry, balls, penalties = {}, [], Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream, strict=True):
            if row[0] == "info":
                if row[1] == "registry":
                    registry[row[3]] = row[4]
                elif row[1] in ("target_runs", "target_overs"):
                    if row[2] != "2":
                        raise ValueError("Unexpected target innings")
                    info[row[1]].append(row[3])
                else:
                    info[row[1]].append(row[2])
            elif row[0] == "ball":
                balls.append(row)
            elif row[0] == "penalty_runs" and row[2] in ("pre", "post"):
                penalties[int(row[1]), row[2]] += int(row[3])
            elif row[0] != "version":
                raise ValueError(f"Unexpected record {row[0]}")

    def first(key, default=""):
        return info.get(key, [default])[0]

    mid = path.stem
    if (not balls or first("match_id") != mid or first("match_type") != "ODI"
            or first("gender") != "male" or len(info["team"]) != 2):
        raise ValueError("Invalid match header")
    day = date.fromisoformat(first("date").replace("/", "-"))
    winner, outcome = first("winner"), first("outcome", "normal")
    if (outcome == "normal" and winner not in info["team"]) or (
            outcome != "normal" and (winner or outcome not in ("tie", "no result"))):
        raise ValueError("Inconsistent outcome")
    per = int(first("balls_per_over"))
    limit = int(first("overs")) * per
    target = int(first("target_runs", "0"))
    chase_limit = over_balls(first("target_overs", "0"), per)
    totals, wickets, legal, seq = Counter(), Counter(), Counter(), Counter()
    teams, removed, rows = {}, set(), []
    irregular_clock = False
    for z in balls:
        i = int(z[1])
        over, ball = map(int, z[2].split("."))
        team, striker, partner, bowler = z[3:7]
        if team not in info["team"] or teams.setdefault(i, team) != team:
            raise ValueError("Invalid batting team")
        bat, extras, wide, nb, byes, lb, pen = (int(v or 0) for v in z[7:14])
        if extras != wide + nb + byes + lb + pen or (wide and nb):
            raise ValueError("Inconsistent extras")
        kinds = z[14].split(", ") if z[14] else []
        names = z[15].split(", ") if z[15] else []
        if len(kinds) != len(names) or len(names) > 2:
            raise ValueError("Unpaired wicket fields")
        if (i, registry[striker]) in removed or (i, registry[partner]) in removed:
            raise ValueError("Dismissed player still batting")
        outs = []
        for kind, name in zip(kinds, names):
            if kind == "retired hurt":
                continue
            if kind not in BOWLER_OUTS | OTHER_OUTS or (i, registry[name]) in removed:
                raise ValueError(f"Unexpected dismissal {kind} {name}")
            removed.add((i, registry[name]))
            outs.append(registry[name])
        if not seq[i]:
            totals[i] = penalties[i, "pre"]
        if i <= 2 and legal[i] // per != over:
            irregular_clock = True
        seq[i] += 1
        valid = not (wide or nb)
        rows.append(dict(
            match_id=mid, innings=i, delivery=seq[i], over_num=over, ball_num=ball,
            batting_team=team, batter=striker, batter_id=registry[striker],
            non_striker=partner, non_striker_id=registry[partner], bowler=bowler,
            bowler_id=registry[bowler], runs_off_bat=bat, extras=extras, wides=wide,
            noballs=nb, byes=byes, legbyes=lb, penalty=pen, total_runs_ball=bat+extras,
            is_legal=valid, ball_faced=not wide, wicket_type=z[14], player_dismissed=z[15],
            dismissed_id=outs[0] if outs else "", second_dismissed_id=outs[1] if len(outs)>1 else "",
            wickets_on_ball=len(outs), bowler_wickets=sum(k in BOWLER_OUTS for k in kinds),
            runs_before=totals[i], wickets_before=wickets[i], legal_before=legal[i],
            cumulative_runs=totals[i]+bat+extras, cumulative_wickets=wickets[i]+len(outs),
            balls_bowled=legal[i]+int(valid)))
        totals[i] += bat + extras
        wickets[i] += len(outs)
        legal[i] += int(valid)
        if i <= 2 and wickets[i] > 10:
            raise ValueError("More than ten regulation wickets")

    # Final penalties belong to the scorecard, never to the last striker.
    final = {i: totals[i] + penalties[i, "post"] for i in teams}
    if winner and not first("method"):
        if winner == teams[1]:
            if final[1] - final[2] != int(first("winner_runs")):
                raise ValueError("Run margin does not reconcile")
        elif winner != teams[2] or final[2] < (target or final[1]+1):
            raise ValueError("Chase does not reconcile")
    reasons = []
    if not winner:
        reasons.append(outcome)
    if first("method"):
        reasons.append(first("method"))
    if not target or target != final[1]+1 or chase_limit != limit:
        reasons.append("missing/revised target or quota")
    if irregular_clock or max(legal[1], legal[2]) > limit:
        reasons.append("over count discrepancy")
    if penalties:
        reasons.append("outside-delivery penalty")
    meta = dict(match_id=mid, match_date=day, year=day.year, team1=info["team"][0],
                team2=info["team"][1], venue=first("venue"), city=first("city"),
                event=first("event"), season=first("season"), toss_winner=first("toss_winner"),
                world_cup=mid in world_cup, outcome=outcome, match_winner=winner or None,
                eliminator=first("eliminator") or None, dl_method=first("method") or None,
                target_runs=target or None, target_balls=chase_limit or None,
                scheduled_balls=limit, balls_per_over=per, state_exclusion=" | ".join(reasons))
    for i in (1, 2):
        meta.update({f"innings{i}_total": final.get(i), f"innings{i}_legal": legal.get(i),
                     f"innings{i}_team": teams.get(i), f"innings{i}_pre": penalties[i, "pre"],
                     f"innings{i}_post": penalties[i, "post"]})
    return meta, rows


def prepare(rows, matches):
    df = pd.DataFrame(rows)
    # Keep final targets and end-of-innings totals in the match table only.
    fields = ["match_id", "match_date", "year", "world_cup", "match_winner", "outcome",
              "dl_method", "state_exclusion", "scheduled_balls", "target_runs"]
    df = df.merge(matches[fields], on="match_id", validate="many_to_one")
    df["regulation"] = df.innings.le(2)
    df["innings_end"] = ~df.duplicated(["match_id", "innings"], keep="last")
    df["batting_team_won"] = (df.batting_team == df.match_winner).astype("boolean").where(
        df.regulation & df.match_winner.notna())
    df["state_eligible"] = df.regulation & df.state_exclusion.eq("")
    df["target"] = df.pop("target_runs").where(df.state_eligible & df.innings.eq(2)).astype("Int32")
    for suffix, legal, runs in [("_before", "legal_before", "runs_before"),
                                 ("", "balls_bowled", "cumulative_runs")]:
        df["balls_remaining"+suffix] = (df.scheduled_balls - df[legal]).where(
            df.state_eligible).astype("Int32")
        df["runs_remaining"+suffix] = (df.target - df[runs]).clip(lower=0).astype("Int32")
    df["match_date"] = pd.to_datetime(df.match_date)
    for col in ["match_winner", "dl_method"]:
        df[col] = df[col].astype("string")
    return df


def batting_appearances(x):
    """One observed appearance per match, regulation innings and registry ID.

    Caller supplies regulation events. Include both ends and dismissals without
    an event at either end (e.g. timed out). No deliveries are synthesized.
    """
    key = ["match_id", "innings"]
    parts = []
    for field in ("batter_id", "non_striker_id", "dismissed_id", "second_dismissed_id"):
        subset = x.loc[x[field].notna() & x[field].ne(""), key+[field]]
        parts.append(subset.drop_duplicates().rename(columns={field:"batter_id"}))
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def batting_totals(df):
    x = df.loc[df.regulation]
    stats = x.groupby("batter_id").agg(runs=("runs_off_bat", "sum"), balls=("ball_faced", "sum"))
    outs = pd.concat([x.dismissed_id, x.second_dismissed_id])
    counts = outs[outs.ne("")].value_counts()
    appearances = batting_appearances(x).groupby("batter_id").size()
    stats = stats.reindex(appearances.index, fill_value=0)
    stats["innings"] = appearances
    stats.index.name = "batter_id"
    stats["dismissals"] = counts.reindex(stats.index, fill_value=0)
    stats["average"] = (stats.runs / stats.dismissals.where(stats.dismissals.gt(0))).round(2)
    labels = pd.concat([x[["batter_id","batter"]],
                        x[["non_striker_id","non_striker"]].set_axis(["batter_id","batter"], axis=1)])
    labels = labels.groupby(["batter_id","batter"]).size().reset_index(name="n")
    labels = labels.sort_values(["n","batter"],ascending=[False, True])
    stats["aliases"] = labels.groupby("batter_id").batter.agg(" | ".join)
    stats["batter"] = labels.drop_duplicates("batter_id").set_index("batter_id").batter
    # A player dismissed without ever standing at either end has no observed
    # striker label. Recover the name only from the matching dismissal slot.
    if stats.batter.isna().any():
        for row in x.loc[x.dismissed_id.ne("")].itertuples():
            dismissed = [v for v in (row.dismissed_id, row.second_dismissed_id) if v]
            people = [name for kind, name in zip(row.wicket_type.split(", "), row.player_dismissed.split(", "))
                      if kind != "retired hurt"]
            for pid, name in zip(dismissed, people, strict=True):
                if pd.isna(stats.at[pid, "batter"]):
                    stats.loc[pid, ["batter", "aliases"]] = name
    if stats.batter.isna().any() or stats.dismissals.sum() != x.wickets_on_ball.sum():
        raise ValueError("Unreconciled batter identities or dismissals")
    return stats.reset_index()


def build(root=ROOT, out=None):
    raw, out = root/"data/raw", out or root/"data/processed/state"
    paths = sorted((raw/"odis").glob("*.csv"))
    wc = {p.stem for p in (raw/"worldcup").glob("*.csv")}
    if not paths or not wc or not wc.issubset({p.stem for p in paths}):
        raise ValueError("Check ODI and World Cup input folders")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        matches, rows = [], []
        writer = None
        try:
            for n, path in enumerate(paths, 1):
                try:
                    meta, batch = read_match(path, wc)
                except Exception as exc:
                    raise ValueError(f"Invalid match {path.stem}: {exc}") from exc
                matches.append(meta)
                rows.extend(batch)
                if n % 100 == 0 or n == len(paths):
                    frame = prepare(rows, pd.DataFrame(matches))
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(tmp/"deliveries.parquet", table.schema)
                    writer.write_table(table)
                    rows.clear()
        finally:
            if writer is not None:
                writer.close()
        pd.DataFrame(matches).to_csv(tmp/"matches.csv", index=False)
        x = pd.read_parquet(tmp/"deliveries.parquet", columns=[
            "match_id","innings","delivery","regulation","batter_id","batter","non_striker_id",
            "non_striker","runs_off_bat","ball_faced","dismissed_id","second_dismissed_id",
            "wickets_on_ball","state_eligible","player_dismissed","wicket_type"])
        if x.duplicated(["match_id","innings","delivery"]).any() or x.match_id.nunique()!=len(paths):
            raise ValueError("Duplicate delivery or missing match")
        stats = batting_totals(x)
        stats.to_csv(tmp/"batting.csv", index=False)
        for filename in ("deliveries.parquet","matches.csv","batting.csv"):
            (tmp/filename).replace(out/filename)
        print(f"{len(paths)} matches, {len(x)} deliveries, {x.regulation.sum()} regulation, "
              f"{x.state_eligible.sum()} eligible states, {len(stats)} batting IDs")
    return out


if __name__ == "__main__":
    build()
