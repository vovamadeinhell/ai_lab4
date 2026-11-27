"""Графики с одинаковым масштабом по осям в каждой системе координат."""

from collections import Counter
from html import escape
from math import ceil, floor, hypot

COLORS = ("#0072b2", "#b84a13", "#008765", "#935797", "#967000", "#4a68a2", "#b23870", "#596d39")


def color(label):
    return COLORS[(label - 1) % len(COLORS)]


def write_plot(path, title, points, panels, *, normalized=False, scaled=False):
    """Строит исходную диаграмму или сравнивает две обученные модели."""
    width = 575 * len(panels)
    step = 0.25 if normalized else 5
    all_points = [(0, 0), *points]
    for _, model in panels:
        if model:
            all_points.extend(
                n["endpoint"] if scaled else n["weight"] for n in model["neurons"]
                if not scaled or n["endpoint"] is not None
            )
    xs, ys = zip(*all_points)
    xmin, ymin = (floor(min(values) / step) * step - step / 2 for values in (xs, ys))
    xmax, ymax = (ceil(max(values) / step) * step + step / 2 for values in (xs, ys))
    units = min(495 / (xmax - xmin), 302 / (ymax - ymin))
    plot_width, plot_height = units * (xmax - xmin), units * (ymax - ymin)

    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="451" '
                f'viewBox="0 0 {width} 451" role="img" aria-label="{escape(title)}">',
                '<rect width="100%" height="100%" fill="#fff"/>',
                '<g font-family="Arial, DejaVu Sans, sans-serif" fill="#17232e">']

    def label(x, y, value, size=15, align="middle"):
        elements.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" '
                        f'font-size="{size}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, stroke, thickness=1, dash=""):
        elements.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                        f'stroke="{stroke}" stroke-width="{thickness}" stroke-dasharray="{dash}"/>')

    label(width / 2, 25, title, 22)
    for index, (subtitle, model) in enumerate(panels):
        middle = 575 * index + 287.5
        left, top = middle - plot_width / 2, 68 + (302 - plot_height) / 2
        right, bottom = left + plot_width, top + plot_height

        def xy(point):
            x, y = point
            return left + (x - xmin) * units, bottom - (y - ymin) * units

        label(middle, 52, subtitle, 17)
        for tick in range(ceil(xmin / step), floor(xmax / step) + 1):
            value = tick * step
            px, _ = xy((value, 0))
            line(px, top, px, bottom, "#788793" if tick == 0 else "#d9e0e5")
            label(px, bottom + 17, f"{value:g}", 13)
        for tick in range(ceil(ymin / step), floor(ymax / step) + 1):
            value = tick * step
            _, py = xy((0, value))
            line(left, py, right, py, "#788793" if tick == 0 else "#d9e0e5")
            label(left - 8, py + 4, f"{value:g}", 13, "end")
        elements.append(f'<rect x="{left:.2f}" y="{top:.2f}" width="{plot_width:.2f}" '
                        f'height="{plot_height:.2f}" fill="none" stroke="#a1aeb7"/>')
        label(right, bottom + 37, "x₁ / M" if normalized else "x₁")
        label(left, top - 8, "x₂ / M" if normalized else "x₂")
        group_labels = model["labels"] if model else [0] * len(points)
        for (point, owner), count in Counter(zip(points, group_labels)).items():
            px, py = xy(point)
            fill = color(owner) if owner else "#304f66"
            elements.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4.8" fill="{fill}" '
                            'fill-opacity=".78" stroke="white" stroke-width="1"/>')
            if count > 1:
                label(px + 7, py - 5, f"×{count}", 12, "start")
        if model:
            ox, oy = xy((0, 0))
            for neuron in model["neurons"]:
                j = neuron["neuron"]
                stroke = color(j)
                vector = neuron["endpoint"] if scaled else neuron["weight"]
                if vector is None:
                    continue
                ex, ey = xy(vector)
                dash = "" if neuron["assigned"] else "4 4"
                line(ox, oy, ex, ey, stroke, 2.2, dash)
                length = hypot(ex - ox, ey - oy)
                if length >= 10:
                    ux, uy = (ex - ox) / length, (ey - oy) / length
                    points_list = ((ex, ey), (ex - 9 * ux + 4 * uy, ey - 9 * uy - 4 * ux),
                                   (ex - 9 * ux - 4 * uy, ey - 9 * uy + 4 * ux))
                    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points_list)
                    elements.append(f'<polygon points="{coords}" fill="{stroke}"/>')
                label(ex + 8, ey + 13, j, 15, "start")
                if scaled:
                    cx, cy = xy(neuron["centroid"])
                    line(cx - 5, cy - 5, cx + 5, cy + 5, "#17232e", 2)
                    line(cx - 5, cy + 5, cx + 5, cy - 5, "#17232e", 2)
    if normalized:
        label(width / 2, 435, "Цвет точки — нейрон-победитель · пунктир — пустой кластер", 16)
    elif scaled:
        label(width / 2, 435, "Стрелка — масштабированный вектор · крестик — среднее точек кластера", 16)
    elements.append("</g></svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
