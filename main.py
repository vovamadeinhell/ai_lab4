"""Лабораторная работа № 4. Запуск: python3 main.py --help."""

import argparse
import csv
import json
from pathlib import Path
from platform import python_version
from statistics import median
from time import perf_counter_ns

from kohonen import (FATIGUE_DECAY, FATIGUE_STRENGTH, cluster_scores, describe,
                     normalize, train, training_plan)
from plots import write_plot

BASE = Path(__file__).resolve().parent
DEFAULT_VARIANT = 14
MODES = ("wta", "fatigue")
LABELS = {"wta": "Классический WTA", "fatigue": "WTA с утомляемостью"}


def load_variant(variant):
    with (BASE / "variants.csv").open(newline="", encoding="utf-8") as stream:
        return [(int(row["x1"]), int(row["x2"])) for row in csv.DictReader(stream)
                if int(row["variant"]) == variant]


def compare(raw, clusters, epochs, seed, repeats):
    normalized, scale = normalize(raw)
    initial, plan = training_plan(len(raw), clusters, epochs, seed)
    times = {mode: [] for mode in MODES}
    latest = {}
    for mode in MODES:
        train(normalized, initial, plan, fatigue=mode == "fatigue")
    for repeat in range(repeats):
        for mode in MODES if repeat % 2 == 0 else MODES[::-1]:
            start = perf_counter_ns()
            latest[mode] = train(normalized, initial, plan, fatigue=mode == "fatigue")
            times[mode].append((perf_counter_ns() - start) / 1_000_000)
    methods = {}
    for mode in MODES:
        methods[mode] = describe(raw, normalized, scale, latest[mode])
        methods[mode]["median_ms"] = median(times[mode])
        methods[mode]["times_ms"] = times[mode]
    return {
        "scale": scale, "initial_weights": initial, "normalized_points": normalized,
        "alpha_first": plan[0][0], "alpha_last": plan[-1][0], "methods": methods,
    }


def save(output, raw, result):
    output.mkdir(parents=True, exist_ok=True)
    variant = result["variant"]
    methods = result["methods"]
    (output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "assignments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("point", "x1", "x2", "x1_normalized", "x2_normalized", *MODES))
        for i, ((x, y), (nx, ny)) in enumerate(zip(raw, result["normalized_points"])):
            writer.writerow((i + 1, x, y, f"{nx:.8f}", f"{ny:.8f}",
                             *(methods[mode]["labels"][i] for mode in MODES)))
    title = f"Вариант {variant}"
    panels = [(LABELS[mode], methods[mode]) for mode in MODES]
    write_plot(output / "points.svg", f"{title} · исходные точки", raw, [("Обучающая выборка", None)])
    write_plot(output / "normalized.svg", f"{title} · веса в нормированных координатах",
               result["normalized_points"], panels, normalized=True)
    write_plot(output / "scaled.svg", f"{title} · веса в исходных координатах", raw, panels, scaled=True)


def main():
    parser = argparse.ArgumentParser(description="ЛР4. Сеть Кохонена с обновлением победителя.")
    parser.add_argument("--variant", type=int, choices=range(1, 29), default=DEFAULT_VARIANT,
                        metavar="1–28", help=f"номер варианта (по умолчанию {DEFAULT_VARIANT})")
    parser.add_argument("--clusters", type=int, help="заданное число кластеров вместо оценки по силуэту")
    parser.add_argument("--epochs", type=int, default=150, help="число общих эпох (по умолчанию 150)")
    parser.add_argument("--seed", type=int, default=42, help="начальное число генератора (по умолчанию 42)")
    parser.add_argument("--repeats", type=int, default=21, help="число замеров времени каждого метода")
    parser.add_argument("--output", type=Path, help="папка результатов")
    args = parser.parse_args()
    if args.epochs < 2 or args.repeats < 1:
        parser.error("нужно не менее двух эпох и одного замера")

    raw = load_variant(args.variant)
    scores = cluster_scores(raw)
    estimated = max(sorted(scores), key=scores.get)
    clusters = estimated if args.clusters is None else args.clusters
    if not 2 <= clusters <= len(set(raw)):
        parser.error("число кластеров должно быть от 2 до числа различных точек")

    result = compare(raw, clusters, args.epochs, args.seed, args.repeats)
    result.update(
        variant=args.variant, points=raw, clusters=clusters, estimated_clusters=estimated,
        silhouette=scores, seed=args.seed, epochs=args.epochs, repeats=args.repeats,
        fatigue_decay=FATIGUE_DECAY, fatigue_strength=FATIGUE_STRENGTH, python=python_version(),
    )
    output = args.output or BASE / "results" / f"variant_{args.variant:02}"
    save(output, raw, result)

    print(f"Вариант {args.variant}. Объектов: {len(raw)}. Выходных нейронов: {clusters}.")
    print("Силуэт по k:", ", ".join(f"{k} → {scores[k]:.3f}" for k in sorted(scores)))
    print(f"Эпохи: {args.epochs} · α: {result['alpha_first']:.2f} → {result['alpha_last']:.2f}")
    for mode, model in result["methods"].items():
        counts = ", ".join(str(n["assigned"]) for n in model["neurons"])
        print(f"{LABELS[mode]}: {model['median_ms']:.3f} мс (медиана), "
              f"СКО {model['rms']:.4f}, объектов по нейронам: {counts}.")
    print(f"Результаты и графики: {output}")


if __name__ == "__main__":
    main()
