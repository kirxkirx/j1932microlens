"""Freeze the published successful visits and representative measured camera footprints."""
import csv
import gzip
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from lxml import html

HERE = Path(__file__).resolve().parent
UPLOADS = Path("/var/www/tau.kirx.net/htdocs/unmw/uploads")
ARCHIVE = Path("/mnt/nmwttu1/NMW-TexasTech_archive")
LATE_ARCHIVE = Path("/mnt/nmwttu2/good_wcs_fd_images")
DAY_ZERO = datetime(2025, 12, 23, tzinfo=timezone.utc)


def day(date):
    return (date.replace(tzinfo=timezone.utc) - DAY_ZERO).total_seconds() / 86400


def collect_visits():
    index = html.parse(str(UPLOADS / "index.html"))
    pages = sorted(set(a for a in index.xpath("//a/@href") if re.fullmatch(r"[0-9]{8}_(morning|evening)_summary\.html", a)))
    visits, statuses, raw = {}, defaultdict(set), Counter()
    for name in pages:
        table = html.parse(str(UPLOADS / name))
        headers = [c.text_content().strip() for c in table.xpath("//tr[th][1]/th")]
        for tr in table.xpath("//tr[td]"):
            cells = tr.xpath("./td")
            data = {key: cell.text_content().strip() for key, cell in zip(headers, cells)}
            if data.get("Status") not in ("OK", "ERROR", "ROOF CLOSED"):
                continue
            date = data["Obs.Time(UTC)"]
            utc = datetime.fromisoformat(f"{date[6:10]}-{date[3:5]}-{date[:2]}{date[10:]}")
            key = day(utc), data["Field"], data["Camera"]
            status = data["Status"]
            raw[status] += 1
            statuses[key].add(status)
            if status != "OK":
                continue
            limit = float(data["mag.lim."]) if data["mag.lim."] else np.nan
            log = cells[headers.index("Log")].xpath(".//a/@href")[0].strip("./")
            # Keep the last indexed successful reduction of the same exposure pair.
            visits[key] = limit, log
    print("Published pages, all rows by status, unique visits, unique OK:", len(pages), dict(raw), len(statuses), len(visits))
    print("Finite OK depths and field-camera count:", sum(np.isfinite(v[0]) for v in visits.values()), len({k[1] for k in visits}))
    return visits


def plate_inventory():
    plates = defaultdict(list)
    for f in ARCHIVE.glob("wcs_fd_*.fits"):
        match = re.match(r"wcs_fd_(.*?)_(\d{4}-\d{2}-\d{2})_", f.name)
        if match:
            plates[match[1]].append((day(datetime.fromisoformat(match[2])), f))
    # This later archive is organized by observing group. One frame per pair
    # suffices to establish the orientation and scale for that field and period.
    for folder in LATE_ARCHIVE.iterdir():
        match = re.match(r"img_(\d{4}-\d{2}-\d{2})_CI_(.*?)_\d{6}_TTU", folder.name)
        if match:
            plates[match[2]].append((day(datetime.fromisoformat(match[1])), folder))
    return {name: sorted(items) for name, items in plates.items()}


def footprint(plate):
    if plate.is_dir():
        plate = next(iter(sorted(plate.glob("wcs_fd_*.fits"))), None)
        if plate is None:
            raise ValueError("Group has no calibrated WCS image")
    header = fits.getheader(plate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header)
    nx, ny = wcs.pixel_shape
    corners = np.array([[10, 10], [nx-11, 10], [nx-11, ny-11], [10, ny-11]])
    edges = np.concatenate([np.linspace(a, b, 10, endpoint=False) for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    radec = wcs.all_pix2world(edges, 0)
    if not np.all(np.isfinite(radec)):
        raise ValueError("Nonfinite WCS boundary")
    return radec, str(plate)


def main():
    visits = collect_visits()
    plates = plate_inventory()
    by_season = defaultdict(list)
    for t, field, camera in visits:
        by_season[field, int(t // 90)].append(t)
    boundary, plate_files, ids = [], [], {}
    for group, times in sorted(by_season.items()):
        field, _ = group
        center = np.median(times)
        for _, path in sorted(plates[field], key=lambda p: (abs(p[0]-center), p[1])):
            try:
                sky, used = footprint(path)
                break
            except (ValueError, OSError):
                continue
        else:
            raise ValueError(f"No measured footprint for {field}")
        ids[group] = len(boundary)
        boundary.append(sky)
        plate_files.append(used)
    np.savez_compressed(HERE / "footprints.npz", boundary=np.asarray(boundary), plate_files=np.asarray(plate_files))
    with gzip.open(HERE / "visits.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["day", "field_camera", "camera", "limiting_magnitude", "footprint", "log"])
        for (t, field, camera), (limit, log) in sorted(visits.items()):
            writer.writerow([f"{t:.10f}", field, camera, limit, ids[field, int(t//90)], log])
    print("Seasonal footprints, dates, depth percentiles:", len(boundary), min(k[0] for k in visits), max(k[0] for k in visits), np.nanpercentile([v[0] for v in visits.values()], [10,50,90]))


if __name__ == "__main__":
    main()
