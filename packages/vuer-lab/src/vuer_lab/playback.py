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
BUDGET = 12_000_000  # bytes of one scene, for a page that opens in a few seconds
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
        self.kept, left = nearest(model, rest)
        write_files(model, self.kept, self.folder / MODEL)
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
    """The scene with only the geoms ``kept``. Its files come from ``write_files``."""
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


def write_files(model, kept, out) -> None:
    """Write the meshes and the pictures of the geoms ``kept``."""
    out = Path(out)
    out.mkdir(parents=True)
    for m in _meshes(model, kept):
        (out / f"mesh{m}.obj").write_text(_obj(model, m))
    for t in _pictures(model, kept):
        at, size = model.tex_adr[t], _size(model, t)
        pixels = model.tex_data[at : at + np.prod(size)].reshape(size)
        (out / f"texture{t}.png").write_bytes(_png(pixels))


def _seen(model, g):
    material = model.geom_matid[g]
    alpha = (model.mat_rgba[material] if material >= 0 else model.geom_rgba[g])[3]
    return (
        model.geom_group[g] < _SEEN and alpha > 0 and model.geom_type[g] < len(_TYPES)
    )


def nearest(model, data, budget=BUDGET) -> tuple[list[int], list[str]]:
    """The geoms that fit into the budget, near the moving parts first, and the others.

    Nothing is taken from beyond the first one that does not fit. Otherwise small parts
    of far things would hang in the air.
    """
    shown = [g for g in range(model.ngeom) if _seen(model, g)]
    moves = _moves(model)[model.geom_bodyid]
    spots = np.concatenate(
        [_corners(model, data, g) for g in shown if moves[g]] or [np.zeros((1, 3))]
    )
    low, high = spots.min(0), spots.max(0)

    def away(g):
        if moves[g]:
            return 0.0
        own = _corners(model, data, g)
        gaps = [own - own.clip(low, high)]
        if model.geom_type[g] != _MESH:  # the corners of a large floor are far away
            middle, half = _box(model, g)
            turned = data.geom_xmat[g].reshape(3, 3)
            near = (spots - data.geom_xpos[g]) @ turned - middle
            gaps.append(near - near.clip(-half, half))
        return float(min(np.linalg.norm(gap, axis=1).min() for gap in gaps))

    kept, left, paid, used, edge = [], [], set(), 0, np.inf
    for far, g in sorted((away(g), g) for g in shown):
        needs = _needs(model, g)
        cost = sum(size for what, size in needs.items() if what not in paid)
        if used + cost > budget or far > edge:
            edge = min(edge, far or np.inf)
            left.append(f"{_name(model.geom(g), 'geom')}, {far:.2g} m away")
            continue
        kept.append(g)
        paid |= needs.keys()
        used += cost
    return sorted(kept), left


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


def _needs(model, g):
    """The files that a geom needs and about how many bytes they have."""
    needs = {("geom", g): 200}
    if model.geom_type[g] == _HFIELD:
        h = model.geom_dataid[g]
        needs["hfield", h] = 7 * model.hfield_nrow[h] * model.hfield_ncol[h]
    if model.geom_type[g] == _MESH:
        m = model.geom_dataid[g]
        needs["mesh", m] = 30 * model.mesh_vertnum[m] + 40 * model.mesh_facenum[m]
    if (t := _picture(model, model.geom_matid[g])) is not None:
        needs["texture", t] = np.prod(_size(model, t)) // 2
    return needs


def _picture(model, material):
    """The texture with the colours of a material."""
    if material < 0:
        return None
    found = [int(t) for t in model.mat_texid[material][:2] if t >= 0]
    return found[0] if found else None


def _size(model, t):
    return model.tex_height[t], model.tex_width[t], model.tex_nchannel[t]


def _materials(model, kept):
    return sorted({m for g in kept if (m := model.geom_matid[g]) >= 0})


def _pictures(model, kept):
    found = (_picture(model, m) for m in _materials(model, kept))
    return sorted({t for t in found if t is not None})


def _meshes(model, kept, kind=_MESH):
    return sorted({model.geom_dataid[g] for g in kept if model.geom_type[g] == kind})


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
    for h in _meshes(model, kept, _HFIELD):
        rows, cols = model.hfield_nrow[h], model.hfield_ncol[h]
        made = ET.SubElement(assets, "hfield", name=f"hfield{h}")
        made.attrib |= {"nrow": str(rows), "ncol": str(cols)}
        made.set("size", _text(model.hfield_size[h]))
        heights = model.hfield_data[model.hfield_adr[h] :][: rows * cols]
        # A file begins with the row that is farthest away.
        made.set("elevation", _text(heights.reshape(rows, cols)[::-1].ravel()))
    for m in _meshes(model, kept):
        ET.SubElement(
            assets, "mesh", name=f"mesh{m}", file=f"mesh{m}.obj", inertia="shell"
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
    if kind in ("mesh", "hfield"):
        made.set(kind, f"{kind}{model.geom_dataid[g]}")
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


def _obj(model, m):
    """A mesh as Wavefront OBJ, with its normals and its texture coordinates."""

    def part(name, count):
        at = getattr(model, f"mesh_{name}adr")[m]
        return slice(at, at + count)

    faces = part("face", model.mesh_facenum[m])
    vert = model.mesh_vert[part("vert", model.mesh_vertnum[m])]
    norm = model.mesh_normal[part("normal", model.mesh_normalnum[m])]
    lines = [f"v {x:.5g} {y:.5g} {z:.5g}" for x, y, z in vert]
    lines += [f"vn {x:.3g} {y:.3g} {z:.3g}" for x, y, z in norm]
    corners = [model.mesh_face[faces] + 1, model.mesh_facenormal[faces] + 1]
    if model.mesh_texcoordadr[m] >= 0:
        spots = model.mesh_texcoord[part("texcoord", model.mesh_texcoordnum[m])]
        lines += [f"vt {u:.5g} {1 - v:.5g}" for u, v in spots]
        corners.insert(1, model.mesh_facetexcoord[faces] + 1)
        form = "f {}/{}/{} {}/{}/{} {}/{}/{}"
    else:
        form = "f {}//{} {}//{} {}//{}"
    table = np.stack(corners, -1).reshape(len(corners[0]), -1)
    lines += [form.format(*row) for row in table.tolist()]
    return "\n".join(lines) + "\n"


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
