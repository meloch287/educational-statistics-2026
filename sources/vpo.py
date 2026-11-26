"""Строки 06 и 11 раздела 2.2 формы ВПО-1. Очная форма, государственные и муниципальные вузы."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd

LEVELS = ["Бакалавриат", "Специалитет", "Магистратура"]
RF = "Российская Федерация"
BASE = "https://minobrnauki.gov.ru/upload/"
ARCHIVES = {
    2024: ("2024/12/Своды ВПО-1 2024 г.zip", "f672664ed11598e943dc62cdce978fa3ef1f6d6d1c407eade29976ac2663a460"),
    2025: ("2025/12/Своды ВПО-1 2025.zip", "1eb264d2ab84657726464d5914e2ea48fbfc4dae7f0fbce3d2d151143211f89e"),
}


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
                if data and not ("выбыло студентов" in data[6][0].lower() and "по неуспеваемости" in data[11][0].lower()):
                    raise ValueError(f"Изменились строки: {file}")
                for level, col in zip(LEVELS, (2, 8, 14)):
                    counts = [data[key][col] if data else None for key in (6, 11)]
                    if data and any(not isinstance(n, (int, float)) or n != int(n) or n < 0 for n in counts):
                        raise ValueError(f"Некорректный счётчик: {file}, {level}")
                    records.append((year, area.strip(), level, *counts, file))
    d = pd.DataFrame(records, columns=["year", "region", "level", "left_n", "academic_n", "file"])
    return d.astype({"left_n": "Int64", "academic_n": "Int64"})


def load(path):
    path = Path(path)
    digest = "34b9a8ce7bce98c423f2c4642169bc9ee73c0a9471a75b6ef0a7e31b92b48c14"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Изменился снимок ВПО-1")
    return checked(pd.read_csv(path, dtype={"left_n": "Int64", "academic_n": "Int64"}))


def checked(d):
    d = d.copy()
    if d.duplicated(["year", "region", "level"]).any():
        raise ValueError("Повтор региональной строки")
    if (d.academic_n > d.left_n).any() or (d[["academic_n", "left_n"]] < 0).any().any():
        raise ValueError("Ошибка в численности")
    keys = ["year", "level"]
    cols = ["left_n", "academic_n"]
    national = d[d.region == RF].set_index(keys)[cols].sort_index()
    regions = d[d.region != RF].groupby(keys)[cols].sum(min_count=1).sort_index()
    pd.testing.assert_frame_equal(national, regions, check_dtype=False)
    d["pct"] = 100 * d.academic_n / d.left_n.where(d.left_n > 0)
    return d


def regional(d):
    totals = (d.loc[d.region != RF].groupby(["region", "year"])[["academic_n", "left_n"]]
              .sum(min_count=1))
    totals["pct"] = 100 * totals.academic_n / totals.left_n.where(totals.left_n > 0)
    return totals.reset_index()


def chart(regions, path):
    wide = regions.pivot(index="region", columns="year", values="pct").dropna()
    x, y = wide[2024].astype(float), wide[2025].astype(float)
    limit = int(max(x.max(), y.max()) // 10 + 1) * 10
    fig, ax = plt.subplots(figsize=(6.8, 4.0), layout="constrained")
    ax.plot([0, limit], [0, limit], color="#737c80", linestyle="--", linewidth=1)
    ax.scatter(x, y, color="#15797c", alpha=.75, s=24)
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Свод 2024 года, %", ylabel="Свод 2025 года, %")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.18)
    fig.savefig(path, dpi=190)
    plt.close(fig)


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
