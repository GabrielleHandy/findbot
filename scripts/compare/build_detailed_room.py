"""Build src/findbot/sim/room_detailed.xml: room.xml with nicer shapes, textures and lights.

The layout is read from room.xml and the art comes from scene.html (the demo page's room), so
object names and positions cannot drift apart. The rover is copied unchanged.

    cd scripts/compare && npm install && cd ../..
    uv run python scripts/compare/build_detailed_room.py
"""
import base64
import io
import json
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
SIM = HERE.parents[1] / "src" / "findbot" / "sim"
ASSETS = SIM / "assets"


def export_from_scene() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "room.json"
        subprocess.run(["node", "shoot.js", "--export", str(out)], cwd=HERE, check=True)
        return json.loads(out.read_text())


def write_obj(path: Path, pieces: list[dict]) -> None:
    """Merge several shapes that share a material into one OBJ file."""
    # Each unique position / normal / texture point is written once, which keeps files small.
    tables: dict[str, dict[str, int]] = {"v": {}, "vt": {}, "vn": {}}
    faces = []

    def number(kind: str, values: list[float], digits: int) -> int:
        line = " ".join(f"{x:.{digits}f}" for x in values)
        return tables[kind].setdefault(line, len(tables[kind]) + 1)

    for piece in pieces:
        p, n, uv = piece["position"], piece["normal"], piece["uv"]
        corners = [
            (
                number("v", p[3 * i : 3 * i + 3], 4),
                number("vt", uv[2 * i : 2 * i + 2], 3),
                number("vn", n[3 * i : 3 * i + 3], 2),
            )
            for i in range(len(p) // 3)
        ]
        index = piece["index"] or list(range(len(corners)))
        for i in range(0, len(index), 3):
            triangle = [corners[index[i + k]] for k in range(3)]
            if len({corner[0] for corner in triangle}) == 3:
                faces.append("f " + " ".join(f"{v}/{vt}/{vn}" for v, vt, vn in triangle))

    lines = [f"{kind} {line}" for kind, table in tables.items() for line in table]
    path.write_text("\n".join(lines + faces) + "\n")


def material(asset: ET.Element, name: str, spec: dict) -> None:
    rgb = [int(spec["color"][i : i + 2], 16) / 255 for i in (1, 3, 5)]
    shine = 1 - spec["roughness"]
    attrs = {
        "name": name,
        "rgba": " ".join(f"{c:.3f}" for c in rgb) + " 1",
        "specular": f"{0.5 * shine:.2f}",
        "shininess": f"{shine:.2f}",
    }
    if spec["texture"]:
        attrs["texture"] = f"tex_{spec['texture']}"
    ET.SubElement(asset, "material", attrs)


def main() -> None:
    room = export_from_scene()
    shutil.rmtree(ASSETS, ignore_errors=True)
    ASSETS.mkdir(parents=True)

    tree = ET.parse(SIM / "room.xml")
    root = tree.getroot()
    root.set("model", "findbot_detailed_room")
    asset, world = root.find("asset"), root.find("worldbody")

    for name, data_url in room["textures"].items():
        image = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB")
        image.thumbnail((512, 512))  # smaller files; the camera is only 640x480
        image.quantize(128).save(ASSETS / f"{name}.png", optimize=True)
        ET.SubElement(asset, "texture", name=f"tex_{name}", type="2d", file=f"assets/{name}.png")
    for name, spec in room["materials"].items():
        material(asset, f"d_{name}", spec)

    # Remove the plain shapes, keep every body (and the rover) where it was.
    bodies = {body.get("name"): body for body in world.findall("body")}
    for owner in [world, *[b for n, b in bodies.items() if n != "rover"]]:
        for geom in owner.findall("geom"):
            owner.remove(geom)

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for mesh in room["meshes"]:
        groups[(mesh["part"], mesh["material"])].append(mesh)

    for (part, mat), pieces in sorted(groups.items()):
        if part == "floor":
            asset.find(f"material[@name='d_{mat}']").set("texrepeat", "2 2")
            ET.SubElement(world, "geom", name="floor", type="plane", size="2.6 2.6 0.1",
                          material=f"d_{mat}")
            continue
        name = f"{part}__{mat}"
        write_obj(ASSETS / f"{name}.obj", pieces)
        ET.SubElement(asset, "mesh", name=name, file=f"assets/{name}.obj", inertia="shell")
        owner = world if part == "world" else bodies[part]
        pos = [-float(v) for v in owner.get("pos", "0 0 0").split()]
        ET.SubElement(owner, "geom", type="mesh", mesh=name, material=f"d_{mat}",
                      pos=" ".join(f"{v:g}" for v in pos), contype="0", conaffinity="0")

    # Softer, warmer light than the classic room.
    visual = root.find("visual")
    visual.find("headlight").attrib.update(
        diffuse="0.25 0.25 0.25", ambient="0.38 0.36 0.34", specular="0.1 0.1 0.1")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="8")
    for light in world.findall("light"):
        world.remove(light)
    world.insert(0, ET.Element("light", pos="-1.4 -1.1 3.2", dir="0.4 0.35 -0.85", directional="true",
                               diffuse="0.55 0.50 0.43", specular="0.15 0.15 0.15", castshadow="true"))
    world.insert(1, ET.Element("light", pos="1.8 1.0 2.4", dir="-0.5 -0.3 -0.8", directional="true",
                               diffuse="0.16 0.19 0.25", specular="0 0 0", castshadow="false"))

    ET.indent(tree)
    tree.write(SIM / "room_detailed.xml", encoding="unicode")
    print(f"Wrote room_detailed.xml with {len(groups)} shape groups and {len(room['textures'])} textures")


if __name__ == "__main__":
    main()
