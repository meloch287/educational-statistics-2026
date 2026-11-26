"""Строки 06-16 раздела 2.2 формы ВПО-1. Очная форма, государственные и муниципальные вузы."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


import pandas as pd

LEVELS = ["Бакалавриат", "Специалитет", "Магистратура"]
RF = "Российская Федерация"
BASE = "https://minobrnauki.gov.ru/upload/"
ARCHIVES = {
    2024: ("2024/12/Своды ВПО-1 2024 г.zip", "f672664ed11598e943dc62cdce978fa3ef1f6d6d1c407eade29976ac2663a460"),
    2025: ("2025/12/Своды ВПО-1 2025.zip", "1eb264d2ab84657726464d5914e2ea48fbfc4dae7f0fbce3d2d151143211f89e"),
    2026: ("2026/12/Своды ВПО-1 2026.zip", "698e8b8f1df04fe452ac14670b8a811c5ef9106e922c81fc280a7f388207c3e3"),
}


FIELDS = {6:"left_n", 7:"switch_n", 8:"transfer_n", 9:"health_n", 10:"voluntary_n",
          11:"academic_n", 13:"discipline_n", 14:"payment_n", 15:"other_n", 16:"start_n"}
COUNTS = list(FIELDS.values())


def extract(archives):
    from python_calamine import CalamineWorkbook

    records = []
    for year, (_, digest) in ARCHIVES.items():
        path = Path(archives) / f"{year}.zip"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Изменился архив ВПО-1 за {year}")
        ext = "xls" if year == 2024 else "xlsx"
        with ZipFile(path) as archive:
            for file in sorted(archive.namelist()):
                if not file.endswith(f"_ГОС_Очная.{ext}"):
                    continue
                book = CalamineWorkbook.from_filelike(BytesIO(archive.read(file)))
                rows = book.get_sheet_by_name("Р2_2").to_python()
                area = rows[0][0]
                if rows[1][0] != "Государственные, Муниципальные" or rows[2][0] != "Очная":
                    raise ValueError(file)
                labels = [rows[6][col].lower() for col in (2, 8, 14)]
                if labels != ["программы бакалавриата", "программы специалитета", "программы магистратуры"]:
                    raise ValueError(f"Изменились графы: {file}")
                data = {int(row[1]): row for row in rows[11:] if str(row[1]).strip()}
                if data and not ("выбыло студентов" in data[6][0].lower() and "по неуспеваемости" in data[11][0].lower() and "начало прошлого" in data[16][0].lower()):
                    raise ValueError(f"Изменились строки: {file}")
                for level, col in zip(LEVELS, (2, 8, 14)):
                    counts = [data[key][col] if data else None for key in FIELDS]
                    if data and any(not isinstance(n, (int, float)) or n != int(n) or n < 0 for n in counts):
                        raise ValueError(f"Некорректный счётчик: {file}, {level}")
                    records.append((year, area.strip(), level, *counts, file))
    d = pd.DataFrame(records, columns=["year", "region", "level", *COUNTS, "file"])
    return d.astype(dict.fromkeys(COUNTS, "Int64"))


def load(path):
    path = Path(path)
    digest = "d3ec587f5b4e1a473ee33eb70e0d7b2ab50e3e06eb804062db047b7a3ba3206d"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Изменился снимок ВПО-1")
    return checked(pd.read_csv(path, dtype=dict.fromkeys(COUNTS, "Int64")))


def checked(d):
    d = d.copy()
    if d.duplicated(["year", "region", "level"]).any():
        raise ValueError("Повтор региональной строки")
    if (d.academic_n > d.left_n).any() or (d[["academic_n", "left_n"]] < 0).any().any():
        raise ValueError("Ошибка в численности")
    keys = ["year", "level"]
    cols = COUNTS
    parts = cols[1:-1]
    if (d[parts].sum(axis=1, min_count=len(parts)) != d.left_n).fillna(False).any():
        raise ValueError("Сумма причин выбытия отличается от строки 06")
    d["rate"] = 1000 * d.academic_n / d.start_n.where(d.start_n > 0)
    d["form"] = "Очная"
    d["sector"] = "Государственные и муниципальные"
    d["territory"] = d.region.eq(RF).map({True:"РФ",False:"Регион"})
    national = d[d.region == RF].set_index(keys)[cols].sort_index()
    regions = d[d.region != RF].groupby(keys)[cols].sum(min_count=1).sort_index()
    pd.testing.assert_frame_equal(national, regions, check_dtype=False)
    d["pct"] = 100 * d.academic_n / d.left_n.where(d.left_n > 0)
    return d


def regional(d):
    totals = (d.loc[d.region != RF].groupby(["region", "year"])[COUNTS]
              .sum(min_count=1))
    totals["pct"] = 100 * totals.academic_n / totals.left_n.where(totals.left_n > 0)
    totals["rate"] = 1000 * totals.academic_n / totals.start_n.where(totals.start_n > 0)
    return totals.reset_index()


if __name__ == "__main__":
    import argparse
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/raw/vpo"))
    parser.add_argument("--output", type=Path, default=Path("data/reference/vpo.csv"))
    args = parser.parse_args()
    args.archives.mkdir(parents=True, exist_ok=True)
    for year, (url, digest) in ARCHIVES.items():
        path = args.archives / f"{year}.zip"
        if not path.exists():
            response = requests.get(BASE + url, timeout=(20, 180))
            response.raise_for_status()
            if sha256(response.content).hexdigest() != digest:
                raise ValueError(f"Изменился архив за {year}")
            path.write_bytes(response.content)
    data = extract(args.archives)
    checked(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
