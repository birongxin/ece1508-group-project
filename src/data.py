import argparse
import json
from pathlib import Path

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent.parent
RAW = BASE_DIR / "data"
PROC = RAW / "processed"
GBFS = "https://tor.publicbikesystem.net/ube/gbfs/v1/en/station_information"
TRIP_COLUMNS = {"start_time", "end_time", "start_station_id", "end_station_id"}
OD_KEYS = ["weekday", "hour", "start_station_id", "end_station_id"]


def fetch_stations():
    response = requests.get(GBFS, timeout=30)
    response.raise_for_status()
    stations = pd.DataFrame(response.json()["data"]["stations"])
    stations.to_csv(RAW / "stations.csv", index=False)
    return stations


def read_trip_file(path, start, end, encoding):
    frames = []
    with pd.read_csv(
        path, low_memory=False, chunksize=250_000, encoding=encoding,
        usecols=lambda name: name.strip().lower() in TRIP_COLUMNS,
    ) as reader:
        for frame in reader:
            frame.columns = frame.columns.str.strip().str.lower()
            if not TRIP_COLUMNS.issubset(frame.columns):
                raise ValueError(f"{path} is missing {sorted(TRIP_COLUMNS - set(frame.columns))}")
            frame["start_time"] = pd.to_datetime(frame.start_time, format="mixed", errors="coerce")
            if start is not None:
                frame = frame.loc[(frame.start_time >= start) & (frame.start_time < end)].copy()
            if frame.empty:
                continue
            frame["end_time"] = pd.to_datetime(frame.end_time, format="mixed", errors="coerce")
            for name in ("start_station_id", "end_station_id"):
                frame[name] = frame[name].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
            frame = frame.dropna(subset=sorted(TRIP_COLUMNS))
            duration = (frame.end_time - frame.start_time).dt.total_seconds() / 3600
            frames.append(frame.assign(duration_hours=duration).loc[duration > 0])
    return frames


def load_trips(start=None, end=None, trip_archive=None):
    paths = [trip_archive] if trip_archive else [
        path for path in sorted(RAW.rglob("*.csv"))
        if path.name != "stations.csv" and PROC not in path.parents
    ]
    if not paths:
        raise FileNotFoundError(f"Extract the Toronto ridership CSV files into {RAW}")
    frames = []
    for path in paths:
        try:
            frames.extend(read_trip_file(path, start, end, "utf-8"))
        except UnicodeDecodeError:
            frames.extend(read_trip_file(path, start, end, "latin-1"))
    if not frames:
        raise ValueError("The input contains no trips in the requested date window")
    return pd.concat(frames, ignore_index=True)


def prepare(start="2025-07-01", end="2025-10-01", n_stations=50,
            train_end="2025-08-16", validation_end="2025-09-01",
            trip_archive=None, output_dir=PROC):
    start, train_end, validation_end, end = map(pd.Timestamp, (start, train_end, validation_end, end))
    if not start < train_end < validation_end < end or n_stations < 2:
        raise ValueError("Use ordered start/train-end/validation-end/end dates and at least two stations")
    output_dir.mkdir(parents=True, exist_ok=True)

    if (RAW / "stations.csv").exists():
        registry = pd.read_csv(RAW / "stations.csv", dtype={"station_id": str})
    else:
        registry = fetch_stations()
        registry["station_id"] = registry.station_id.astype(str)
    known_ids = set(registry.station_id)
    trips = load_trips(start, end, trip_archive)
    trips = trips.loc[trips.start_station_id.isin(known_ids) & trips.end_station_id.isin(known_ids)].copy()

    training = trips.loc[(trips.start_time < train_end) & (trips.end_time < train_end)]
    counts = training.start_station_id.value_counts().add(training.end_station_id.value_counts(), fill_value=0)
    ids = counts.sort_index().nlargest(n_stations).index.tolist()
    if len(ids) < 2:
        raise ValueError("The training period has fewer than two registered stations")

    stations = registry.set_index("station_id").loc[ids].reset_index()
    if stations[["lat", "lon"]].isna().any().any():
        raise ValueError("Coordinates are missing for a selected station")
    stations["capacity"] = pd.to_numeric(stations.get("capacity", 25), errors="coerce")
    stations["capacity"] = stations.capacity.fillna(25).clip(lower=5).astype(int)

    trips = trips.loc[trips.start_station_id.isin(ids) & trips.end_station_id.isin(ids)].copy()
    trips["weekday"] = trips.start_time.dt.dayofweek
    trips["hour"] = trips.start_time.dt.hour
    training = trips.loc[(trips.start_time < train_end) & (trips.end_time < train_end)]
    validation = trips.loc[(trips.start_time >= train_end) & (trips.start_time < validation_end)]
    test = trips.loc[trips.start_time >= validation_end]
    if training.empty or validation.empty or test.empty:
        raise ValueError("Training, validation and test splits must each contain trips among the selected stations")

    days = pd.date_range(start, train_end, inclusive="left").dayofweek.value_counts()
    od = (training.groupby(OD_KEYS).duration_hours
          .agg(count="size", duration_hours=list).reset_index())
    od["count"] = od["count"] / od.weekday.map(days)

    arrivals = (
        training.assign(weekday=training.end_time.dt.dayofweek, hour=training.end_time.dt.hour)
        .groupby(["weekday", "hour", "end_station_id"]).size().rename("count").reset_index()
    )
    arrivals["count"] = arrivals["count"] / arrivals.weekday.map(days)
    arrivals.to_parquet(output_dir / "arrival_rates.parquet", index=False)
    od.to_parquet(output_dir / "od_demand.parquet", index=False)
    trips.sort_values("start_time").to_parquet(output_dir / "trips.parquet", index=False)
    stations.to_csv(output_dir / "stations.csv", index=False)
    split = {name: value.date().isoformat() for name, value in (
        ("start", start), ("train_end", train_end), ("validation_end", validation_end), ("end", end)
    )}
    (output_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    print(f"Prepared {len(stations)} stations: {len(training):,} training, "
          f"{len(validation):,} validation, {len(test):,} test trips")
    return trips, stations, od


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit demand profiles on training dates and prepare held-out replays.")
    parser.add_argument("--start", default="2025-07-01")
    parser.add_argument("--train-end", default="2025-08-16")
    parser.add_argument("--validation-end", default="2025-09-01")
    parser.add_argument("--end", default="2025-10-01")
    parser.add_argument("--n-stations", type=int, default=50)
    parser.add_argument("--trip-archive", type=Path, help="Input CSV or a ZIP containing one CSV")
    parser.add_argument("--output-dir", type=Path, default=PROC)
    prepare(**vars(parser.parse_args()))
