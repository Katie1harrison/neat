from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import FancyArrowPatch

from neat.grid import AtomLocations

res_folder = Path("res")
codes_res = [p for p in res_folder.iterdir() if p.is_dir()]

for res in codes_res:
    locs = AtomLocations.from_json_file(Path(res / "locations.json"))
    bound = locs.min_bound()

    cmap = cm.get_cmap("tab20")
    colors = {}
    num = len(locs.x_visit_locations) + len(locs.z_visit_locations)
    for x_ancilla in range(len(locs.x_visit_locations)):
        colors[f"x_{x_ancilla}"] = cmap(x_ancilla % 10)
    for z_ancilla in range(len(locs.x_visit_locations)):
        colors[f"z_{z_ancilla}"] = cmap(z_ancilla % 10 + 10)

    for tick in range(locs.stage_num - 1):
        _, ax = plt.subplots()
        margin = 0.5
        xmin = bound.xmin - margin
        ymin = bound.ymin - margin
        xmax = bound.xmax + margin
        ymax = bound.ymax + margin

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        for i, loc in enumerate(locs.data_locations):
            x, y = loc[0], loc[1]
            ax.scatter(x, y, color="black", zorder=3)
            ax.text(
                x, y, str(i), color="black", ha="right", va="bottom"
            )

        moving = []
        for x_ancilla in range(len(locs.x_visit_locations)):
            if (
                locs.x_visit_locations[x_ancilla][tick]
                != locs.x_visit_locations[x_ancilla][tick + 1]
            ):
                moving.append(
                    (
                        f"x_{x_ancilla}",
                        locs.x_visit_locations[x_ancilla][tick],
                        locs.x_visit_locations[x_ancilla][tick + 1],
                    )
                )

        for z_ancilla in range(len(locs.z_visit_locations)):
            if (
                locs.z_visit_locations[z_ancilla][tick]
                != locs.z_visit_locations[z_ancilla][tick + 1]
            ):
                moving.append(
                    (
                        f"z_{z_ancilla}",
                        locs.z_visit_locations[z_ancilla][tick],
                        locs.z_visit_locations[z_ancilla][tick + 1],
                    )
                )

        for q, u, v in moving:

            arrow = FancyArrowPatch(
                posA=u,
                posB=v,
                arrowstyle="->",
                color=colors[q],
                mutation_scale=15,
                zorder=2,
            )
            ax.add_patch(arrow)
            mid_x = (u[0] + v[0]) / 2
            mid_y = (u[1] + v[1]) / 2
            ax.text(
                mid_x,
                mid_y,
                q,
                color=colors[q],
                fontsize=8,
                ha="center",
                va="top",
            )

        ax.set_title(
            f"Ancilla Movements at Tick {tick}:({locs.light[tick]}) "
            f"with {tick+1}:({locs.light[tick+1]})"
        )
        plt.savefig(Path(res / f"{tick}.png"))
