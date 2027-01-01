"""Keep what a browser needs to play an episode back: where everything was, and the scene.

DreamLake's ``mujoco`` view moves the joints of a scene in the browser, without physics. So
the scene is written from the compiled model with only what can be seen, and small enough
to load. It needs no files of the task and no help from its author. Cloth and other soft
bodies are not in it, and a colour that changes during an episode stays as at the start.
"""

import json
import struct
import warnings
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

FOLDER = "playback"  # in the folder of a run
ABOUT, MODEL = "about.json", "model"
BUDGET = 16_000_000  # bytes of one scene, for a page that opens in a few seconds
# Points of a mesh that are so many metres apart are joined, if all is too much. What does
# not move gets no coarser than FINE, which nobody sees.
CELLS, FINE, WIDE = (0, 0.001, 0.002, 0.004), 0.002, 1024
_TYPES = "plane hfield sphere capsule ellipsoid cylinder box mesh".split()
_PLANE, _HFIELD, _MESH = 0, _TYPES.index("hfield"), _TYPES.index("mesh")
_FREE, _BALL, _SLIDE = 0, 1, 2
_SEEN = 3  # MuJoCo draws the geoms of the groups 0, 1 and 2, and hides the others


class Track:
    """Writes down where everything is at every step, and the scene.

    The score never depends on it. If something goes wrong, there is a warning and no
    playback.
    """

    def __init__(self, folder):
        self.folder, self.off, self.model = Path(folder), False, None
        self.rows, self.file, self.scenes, self.about = [], None, {}, {}

    def __call__(self, scene, step):
        """Look at the scene after a step. Step 0 is the start, before the policy acts."""
        if self.off:
            return
        try:
            if step == 0:
                self._start(scene)
            if self.file:
                self.rows.append(where(scene.data, *self.columns))
        except Exception as error:
            self._stop(error)

    def save(self, name):
        """Keep the episode that has just ended."""
        if self.off or not self.file:
            return
        try:
            np.save(self.folder / f"{name}.npy", np.stack(self.rows))
            self.about["starts"][name] = self.file
            text = json.dumps(self.about)
            (self.folder / ABOUT).write_text(text, encoding="utf-8")
        except Exception as error:
            self._stop(error)
        self.rows, self.file = [], None

    def _start(self, scene):
        self.rows, self.file = [], None
        model, data = getattr(scene, "model", None), getattr(scene, "data", None)
        if type(model).__name__ != "MjModel" or type(data).__name__ != "MjData":
            self.off = True  # another simulator
            return
        if self.model is None:
            self._begin(model)
        elif model is not self.model and not _alike(model, self.model):
            return  # other meshes, so this start has no playback
        self.columns = columns(model)
        # A task may choose other sizes, places and colours for every start.
        text = scene_xml(model, self.kept)
        if text not in self.scenes:
            self.scenes[text] = f"scene-{len(self.scenes) + 1}.xml"
            (self.folder / MODEL / self.scenes[text]).write_text(text, encoding="utf-8")
        self.file = self.scenes[text]

    def _begin(self, model):
        import mujoco

        # The same for every start, so that the shards of an evaluation share the files.
        rest = mujoco.MjData(model)
        mujoco.mj_kinematics(model, rest)
        mujoco.mj_comPos(model, rest)
        mujoco.mj_camlight(model, rest)
        self.model = model
        self.kept, left, files = nearest(model, rest)
        (self.folder / MODEL).mkdir(parents=True)
        for name, data in files.items():
            (self.folder / MODEL / name).write_bytes(data)
        self.about = {
            "channels": channels(model),
            "camera": camera(model, rest),
            "left_out": left,
            "soft": int(model.nflex + model.nskin),
            "starts": {},
        }

    def _stop(self, error):
        self.off = True
        warnings.warn(f"No playback from here on: {error!r}", stacklevel=3)


def channels(model) -> list[dict]:
    """How the numbers of a row belong to the scene, as ``episode.json`` wants it."""
    loose, found = _loose(model), []
    for j in _joints(model):
        if model.jnt_type[j] == _FREE:
            found.append(_free(model, model.jnt_bodyid[j]))
        else:
            name = _name(model.joint(j), "joint")
            found.append({"kind": "joint", "mj": name, "col": f"qpos.{name}"})
    return found + [_free(model, b) for b in loose]


def columns(model):
    """What to read for ``channels``: places in ``qpos``, and bodies to take the pose of."""
    wide = {_FREE: 7}
    places = [
        model.jnt_qposadr[j] + i
        for j in _joints(model)
        for i in range(wide.get(int(model.jnt_type[j]), 1))
    ]
    return places, _loose(model)


def where(data, places, loose):
    """Where everything is, as one row of numbers."""
    poses = np.hstack([data.xpos[loose], data.xquat[loose]])
    return np.concatenate([data.qpos[places], poses.ravel()]).astype(np.float32)


def _free(model, b):
    body = _name(model.body(b), "body")
    ends = ("x", "y", "z", "qw", "qx", "qy", "qz")
    cols = [f"qpos.{body}.{end}" for end in ends]
    return {"kind": "freejoint", "mj": body, "cols": cols}


def _loose(model):
    """The bodies that the view can only move freely: with a ball joint, or none at all."""
    balls = model.jnt_bodyid[model.jnt_type == _BALL]
    return sorted({*balls.tolist(), *np.flatnonzero(model.body_mocapid >= 0).tolist()})


def _joints(model):
    """The other joints."""
    loose = _loose(model)
    return [j for j in range(model.njnt) if model.jnt_bodyid[j] not in loose]


def _moves(model):
    """For each body whether it can move."""
    moves = (model.body_jntnum > 0) | (model.body_mocapid >= 0)
    for b in range(1, model.nbody):
        moves[b] |= moves[model.body_parentid[b]]
    return moves


def _alike(one, two):
    same = ("names", "jnt_type", "jnt_bodyid", "geom_dataid", "mesh_vert", "mesh_face",
            "tex_data")  # fmt: skip
    return all(np.array_equal(getattr(one, k), getattr(two, k)) for k in same)


def camera(model, data) -> dict | None:
    """The view of a camera that stands still, as ``episode.json`` wants it.

    That is the one with the name ``main``, or else the first one.
    """
    moves = _moves(model)
    moving = np.flatnonzero(moves[model.geom_bodyid])
    for c in sorted(range(model.ncam), key=lambda c: model.camera(c).name != "main"):
        if moves[model.cam_bodyid[c]] or not len(moving):
            continue
        ahead = -data.cam_xmat[c].reshape(3, 3)[:, 2]
        middle = data.geom_xpos[moving].mean(0)
        far = float(ahead @ (middle - data.cam_xpos[c]))
        if far <= 0:
            continue
        return {
            "lookat": np.round(data.cam_xpos[c] + far * ahead, 4).tolist(),
            "distance": round(far, 4),
            "azimuth": round(float(np.degrees(np.arctan2(ahead[1], ahead[0]))), 2),
            "elevation": round(float(np.degrees(np.arcsin(ahead[2].clip(-1, 1)))), 2),
        }
    return None


def scene_xml(model, kept) -> str:
    """The scene with only the geoms ``kept``. Its files come from ``nearest``."""
    root = ET.Element("mujoco", model="scene")
    ET.SubElement(root, "compiler", angle="radian", autolimits="false")
    ET.SubElement(root, "option", gravity="0 0 0")
    light = ET.SubElement(ET.SubElement(root, "visual"), "headlight")
    for key in ("ambient", "diffuse", "specular"):
        light.set(key, _text(getattr(model.vis.headlight, key)))
    _assets(model, kept, ET.SubElement(root, "asset"))
    world = ET.SubElement(root, "worldbody")
    places, loose = {0: world}, _loose(model)
    for b in range(1, model.nbody):
        places[b] = ET.SubElement(
            world if b in loose else places[model.body_parentid[b]],
            "body",
            name=_name(model.body(b), "body"),
            pos=_text(model.body_pos[b]),
            quat=_text(model.body_quat[b]),
        )
        # MuJoCo wants a mass for everything that moves. Nothing falls here.
        ET.SubElement(places[b], "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
        if b in loose:
            ET.SubElement(places[b], "freejoint")
    for j in _joints(model):
        _joint(model, j, places[model.jnt_bodyid[j]])
    for g in kept:
        _geom(model, g, places[model.geom_bodyid[g]])
    for i in range(model.nlight):
        _light(model, i, places[model.light_bodyid[i]])
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def _seen(model, g):
    material = model.geom_matid[g]
    alpha = (model.mat_rgba[material] if material >= 0 else model.geom_rgba[g])[3]
    return (
        model.geom_group[g] < _SEEN and alpha > 0 and model.geom_type[g] < len(_TYPES)
    )


def nearest(model, data, budget=BUDGET) -> tuple[list[int], list[str], dict]:
    """The geoms to keep, the names of the others, and the files of meshes and pictures.

    What moves is always kept. The meshes get coarser while it needs more than half of the
    budget, and up to ``FINE`` while there is no room for everything. The rest of the
    budget, or at least half of it, is for the geoms that are near to what moves. Nothing
    is taken from beyond the first one that does not fit. Otherwise small parts of far
    things would hang in the air.
    """
    shown = [g for g in range(model.ngeom) if _seen(model, g)]
    moves = _moves(model)[model.geom_bodyid]
    first, known = [g for g in shown if moves[g]], {}

    def cost(geoms, paid=()):
        files = {file for g in geoms for file in _files(model, g, cell, known)}
        own = sum(200 + 7 * len(_heights(model, g)) for g in geoms)
        return own + sum(len(known[file]) for file in files - set(paid))

    for cell in CELLS:
        used = cost(first)
        if used <= budget / 2 and (cell >= FINE or cost(shown) <= budget):
            break
    spots = np.concatenate(
        [_corners(model, data, g) for g in first] or [np.zeros((1, 3))]
    )
    low, high = spots.min(0), spots.max(0)

    def away(g):
        own = _corners(model, data, g)
        gaps = [own - own.clip(low, high)]
        if model.geom_type[g] != _MESH:  # the corners of a large floor are far away
            middle, half = _box(model, g)
            turned = data.geom_xmat[g].reshape(3, 3)
            near = (spots - data.geom_xpos[g]) @ turned - middle
            gaps.append(near - near.clip(-half, half))
        return float(min(np.linalg.norm(gap, axis=1).min() for gap in gaps))

    others = [g for g in shown if not moves[g]]
    paid = {file for g in first for file in _files(model, g, cell, known)}
    kept, left, room, edge = first, [], max(budget - used, budget / 2), np.inf
    for far, g in sorted((away(g), g) for g in others):
        more = cost([g], paid)
        if more > room or far > edge:
            edge = min(edge, far or np.inf)
            left.append(f"{_name(model.geom(g), 'geom')}, {far:.2g} m away")
            continue
        kept.append(g)
        paid |= _files(model, g, cell, known)
        room -= more
    return sorted(kept), left, {name: known[name, size] for name, size in paid}


def _corners(model, data, g):
    """Points on a geom in the world: the ones of its mesh, or of a box around it."""
    if model.geom_type[g] == _MESH:
        m = model.geom_dataid[g]
        at = model.mesh_vertadr[m]
        points = model.mesh_vert[at : at + model.mesh_vertnum[m]]
    else:
        middle, half = _box(model, g)
        points = middle + half * np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(
            -1, 3
        )
    return points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]


def _box(model, g):
    """The middle and half the size of the box around a geom, in its own directions."""
    if model.geom_type[g] == _PLANE:  # a size of 0 means that it has no end
        wide, deep, _ = model.geom_size[g]
        return np.zeros(3), np.array([wide or 1e3, deep or 1e3, 0])
    return np.split(model.geom_aabb[g], 2)


def _files(model, g, cell, known):
    """The names of the files that a geom needs. What is in them goes into ``known``."""
    files = set()
    if model.geom_type[g] == _MESH:
        m = model.geom_dataid[g]
        files.add((f"mesh{m}.msh", cell))
        if (f"mesh{m}.msh", cell) not in known:
            known[f"mesh{m}.msh", cell] = _mesh(model, m, cell)
    if (t := _picture(model, model.geom_matid[g])) is not None:
        files.add((f"texture{t}.png", cell > 0))
        if (f"texture{t}.png", cell > 0) not in known:
            known[f"texture{t}.png", cell > 0] = _texture(
                model, t, WIDE if cell else None
            )
    return files


def _heights(model, g):
    """The heights of a terrain, which are numbers in the scene."""
    if model.geom_type[g] != _HFIELD:
        return ()
    h = model.geom_dataid[g]
    rows, cols = model.hfield_nrow[h], model.hfield_ncol[h]
    heights = model.hfield_data[model.hfield_adr[h] :][: rows * cols]
    # A file begins with the row that is farthest away.
    return heights.reshape(rows, cols)[::-1].ravel()


def _picture(model, material):
    """The texture with the colours of a material."""
    if material < 0:
        return None
    found = [int(t) for t in model.mat_texid[material][:2] if t >= 0]
    return found[0] if found else None


def _texture(model, t, wide=None) -> bytes:
    """A picture as PNG. Takes every second pixel, or fewer, if it is wider than ``wide``."""
    size = model.tex_height[t], model.tex_width[t], model.tex_nchannel[t]
    at, step = model.tex_adr[t], 1
    while wide and size[1] // step > wide and size[1] % (2 * step) == 0:
        step *= 2
    pixels = model.tex_data[at : at + np.prod(size)].reshape(size)
    return _png(pixels[::step, ::step])


def _materials(model, kept):
    return sorted({m for g in kept if (m := model.geom_matid[g]) >= 0})


def _pictures(model, kept):
    found = (_picture(model, m) for m in _materials(model, kept))
    return sorted({t for t in found if t is not None})


def _meshes(model, kept):
    return sorted({model.geom_dataid[g] for g in kept if model.geom_type[g] == _MESH})


def _assets(model, kept, assets):
    for t in _pictures(model, kept):
        name = f"texture{t}"
        made = ET.SubElement(assets, "texture", name=name, file=f"{name}.png")
        if model.tex_type[t] == 0:
            made.set("type", "2d")
        else:  # six squares, one below the other
            made.attrib |= {"type": "cube", "gridsize": "6 1", "gridlayout": "RLUDFB"}
    for m in _materials(model, kept):
        made = ET.SubElement(assets, "material", name=f"material{m}")
        for key in ("rgba", "emission", "specular", "shininess", "reflectance",
                    "metallic", "roughness", "texrepeat"):  # fmt: skip
            made.set(key, _text(getattr(model, f"mat_{key}")[m]))
        made.set("texuniform", "true" if model.mat_texuniform[m] else "false")
        if (t := _picture(model, m)) is not None:
            made.set("texture", f"texture{t}")
    for g in (g for g in kept if model.geom_type[g] == _HFIELD):
        h = model.geom_dataid[g]
        made = ET.SubElement(assets, "hfield", name=f"hfield{g}")
        made.set("nrow", str(model.hfield_nrow[h]))
        made.set("ncol", str(model.hfield_ncol[h]))
        made.set("size", _text(model.hfield_size[h]))
        made.set("elevation", _text(_heights(model, g)))
    for m in _meshes(model, kept):
        ET.SubElement(
            assets, "mesh", name=f"mesh{m}", file=f"mesh{m}.msh", inertia="shell"
        )


def _joint(model, j, body):
    kind = int(model.jnt_type[j])
    made = ET.SubElement(body, "joint", name=_name(model.joint(j), "joint"))
    made.set("type", ("free", "", "slide", "hinge")[kind])
    if kind >= _SLIDE:
        made.set("pos", _text(model.jnt_pos[j]))
        made.set("axis", _text(model.jnt_axis[j]))
        made.set("ref", _text(model.qpos0[model.jnt_qposadr[j]]))


def _geom(model, g, body):
    kind = _TYPES[int(model.geom_type[g])]
    made = ET.SubElement(
        body, "geom", type=kind, contype="0", conaffinity="0", mass="0"
    )
    made.set("group", str(model.geom_group[g]))
    made.set("pos", _text(model.geom_pos[g]))
    made.set("quat", _text(model.geom_quat[g]))
    if kind == "mesh":
        made.set("mesh", f"mesh{model.geom_dataid[g]}")
    elif kind == "hfield":
        made.set("hfield", f"hfield{g}")
    else:
        made.set("size", _text(model.geom_size[g]))
    if model.geom_matid[g] >= 0:
        made.set("material", f"material{model.geom_matid[g]}")
    else:
        made.set("rgba", _text(model.geom_rgba[g]))


def _light(model, i, body):
    made = ET.SubElement(
        body,
        "light",
        type=("spot", "directional", "point")[min(int(model.light_type[i]), 2)],
    )
    for key in (
        "pos",
        "dir",
        "ambient",
        "diffuse",
        "specular",
        "attenuation",
        "cutoff",
        "exponent",
    ):
        made.set(key, _text(getattr(model, f"light_{key}")[i]))


def _name(named, kind):
    return named.name or f"{kind}{named.id}"


def _text(values):
    return " ".join(f"{v:.6g}" for v in np.atleast_1d(values))


def _mesh(model, m, cell=0) -> bytes:
    """A mesh in MuJoCo's own format, MSH. It takes a third of the same as Wavefront OBJ."""

    def rows(name, count):
        at = getattr(model, f"mesh_{name}adr")[m]
        return slice(at, at + count)

    faces = rows("face", model.mesh_facenum[m])
    vert = model.mesh_vert[rows("vert", model.mesh_vertnum[m])]
    parts = [vert, model.mesh_normal[rows("normal", model.mesh_normalnum[m])]]
    corners = [model.mesh_face[faces], model.mesh_facenormal[faces]]
    if textured := model.mesh_texcoordadr[m] >= 0:
        spots = rows("texcoord", model.mesh_texcoordnum[m])
        parts.append(model.mesh_texcoord[spots])
        corners.append(model.mesh_facetexcoord[faces])
    if cell:
        parts, corners = _coarser(parts, corners, cell)
    # In this format a point has one normal. At a sharp edge there are two points.
    _, first, joined = np.unique(_one(corners), return_index=True, return_inverse=True)
    used = [corner.reshape(-1)[first] for corner in corners]
    counts = [len(first), len(first), len(first) * textured, len(corners[0])]
    points = [part[at].astype("<f4") for part, at in zip(parts, used, strict=True)]
    made = [np.array(counts, "<i4"), *points, joined.astype("<i4")]
    return b"".join(part.tobytes() for part in made)


def _coarser(parts, corners, cell):
    """Join all points in a cube of this size, and drop the triangles that vanish."""
    vert, norm, *spots = parts
    low, size = vert.min(0), np.ptp(vert, axis=0).max()
    places = ((vert - low) // min(cell, size / 8)).astype(np.int64)
    _, joined, count = np.unique(
        _one(places.T), return_inverse=True, return_counts=True
    )
    vert = np.stack([np.bincount(joined, vert[:, i]) / count for i in range(3)], 1)
    faces = joined[corners[0]]
    whole = np.flatnonzero((np.roll(faces, 1, axis=1) != faces).all(1))
    _, once = np.unique(_one(np.sort(faces[whole], axis=1).T), return_index=True)
    whole = whole[np.sort(once)]
    if len(whole) < 4:
        return parts, corners
    steps = (norm * 10).round().astype(np.int64)
    _, first, same = np.unique(
        _one(steps.T + 16), return_index=True, return_inverse=True
    )
    corners = [faces, same[corners[1]], *corners[2:]]
    return [vert, steps[first] / 10, *spots], [corner[whole] for corner in corners]


def _one(columns):
    """One number for each row of up to three small numbers, to find the same rows."""
    return sum(
        np.asarray(column, np.int64).reshape(-1) << 21 * i
        for i, column in enumerate(columns)
    )


def _png(pixels):
    height, width, channels = pixels.shape

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(
        ">IIBBBBB", width, height, 8, {1: 0, 3: 2, 4: 6}[channels], 0, 0, 0
    )
    rows = np.concatenate(
        [np.zeros((height, 1), np.uint8), pixels.reshape(height, -1)], 1
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + chunk(b"IEND", b"")
    )
