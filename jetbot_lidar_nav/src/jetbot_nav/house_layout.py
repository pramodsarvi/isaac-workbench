"""Single source of truth for the house geometry (pure python, no pxr/torch needed).

Used by build_house_scene.py (USD) and nav_env.py (fast 2D training sim), so both worlds match.
Boxes are (name, cx, cy, sx, sy, sz). `uniform(a, b)` may return floats or tensors (batched jitter).
"""
WALL_H, WALL_T = 2.5, 0.15
HOUSE_X, HOUSE_Y = 5.0, 4.0  # house spans x[-5,5] y[-4,4]


def wall_boxes(name, a, b, doors=()):
    horiz = abs(b[1] - a[1]) < 1e-6
    lo, hi = (a[0], b[0]) if horiz else (a[1], b[1])
    fixed = a[1] if horiz else a[0]
    cuts = [lo] + [v for d in sorted(doors) for v in d] + [hi]
    out = []
    for i in range(0, len(cuts), 2):
        s, e = cuts[i], cuts[i + 1]
        if e - s < 1e-3:
            continue
        mid, length = (s + e) / 2, e - s
        if horiz:
            out.append((f"{name}_{i // 2}", mid, fixed, length + WALL_T, WALL_T, WALL_H))
        else:
            out.append((f"{name}_{i // 2}", fixed, mid, WALL_T, length + WALL_T, WALL_H))
    return out


def walls():
    b = []
    b += wall_boxes("north", (-5, 4), (5, 4))
    b += wall_boxes("south", (-5, -4), (5, -4), doors=[(-0.5, 0.5)])
    b += wall_boxes("west", (-5, -4), (-5, 4))
    b += wall_boxes("east", (5, -4), (5, 4))
    b += wall_boxes("inner_x", (0, -4), (0, 4), doors=[(-0.5, 0.5)])
    b += wall_boxes("inner_y", (0, 1.5), (5, 1.5), doors=[(2.5, 3.5)])
    return b


# (name, nominal center xy, size xyz, jitter). Spawn zone (-2,0) kept clear.
FURNITURE = [
    ("sofa", (-3.8, 2.8), (2.0, 0.9, 0.8), 0.3),
    ("coffee_table", (-3.0, 1.0), (1.0, 0.6, 0.4), 0.2),
    ("tv_stand", (-4.6, -1.5), (0.4, 1.4, 0.6), 0.0),
    ("dining_table", (-2.5, -2.8), (1.6, 0.9, 0.75), 0.3),
    ("bed", (3.3, 3.0), (2.0, 1.6, 0.5), 0.2),
    ("wardrobe", (4.6, 2.0), (0.6, 1.0, 2.0), 0.0),
    ("kitchen_counter", (3.0, -3.6), (3.0, 0.6, 0.9), 0.0),
    ("island", (2.8, -1.4), (1.4, 0.8, 0.9), 0.25),
    ("box_1", (1.5, 0.3), (0.4, 0.4, 0.4), 0.4),
    ("box_2", (-1.0, -3.0), (0.5, 0.3, 0.3), 0.5),
]


def furniture_boxes(uniform):
    out = []
    for name, (x, y), size, j in FURNITURE:
        jx, jy = uniform(-j, j), uniform(-j, j)  # call order matters: matches the original builder
        out.append((name, x + jx, y + jy, size[0], size[1], size[2]))
    return out
