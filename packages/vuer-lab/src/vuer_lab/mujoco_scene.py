"""A small copy of a MuJoCo scene for a browser, which moves the joints without physics.

It is written from the compiled model, so it needs no files of the task and no help from its
author. It has only what MuJoCo draws by default: the geoms and sites of the groups 0 to 2.
"""

import hashlib
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np

BUDGET = 16_000_000  # bytes of one scene, for a page that opens in a few seconds
# Points of a mesh that are so many metres apart are joined, and pictures are so wide at
# most. Nobody sees the first three. The last is for robots that are too heavy.
LEVELS, FINE = ((0, None), (0.001, 1024), (0.002, 1024), (0.004, 512)), 2
_TYPES = "plane hfield sphere capsule ellipsoid cylinder box mesh mesh".split()
_PLANE, _HFIELD, _MESH = 0, 1, (7, 8)  # the last is a geom with a distance function
_FREE, _BALL, _SLIDE = 0, 1, 2
_GROUPS = 3
_PLAIN = np.float32(
    [0.5, 0.5, 0.5, 1]
)  # a geom of this colour has the one of its material
# What a start may not change, or its meshes and pictures are written again.
_SOLID = """names jnt_type jnt_bodyid geom_type geom_bodyid geom_dataid mesh_vert mesh_normal
    mesh_face mesh_texcoord tex_data""".split()


_LOOKS = [
    f"{kind}_{what}"
    for kind, names in {
        "body": "pos quat",
        "jnt": "pos axis",
        "geom": "type group dataid matid pos quat size rgba",
        "site": "type group matid pos quat size rgba",
        "mat": """rgba texid texrepeat texuniform emission specular shininess reflectance
            metallic roughness""",
        "light": """active mode type castshadow pos dir ambient diffuse specular intensity
            attenuation cutoff exponent bulbradius range""",
    }.items()
    for what in names.split()
]


class Exporter:
    """Writes the scene of each start. What did not change is not computed again."""

    def __init__(self, budget=BUDGET):
        self.budget, self.stamp = budget, None
        self.known, self.away, self.level = {}, set(), 0

    def __call__(self, model) -> dict[str, bytes]:
        """The files of the scene, the scene itself first. Their names tell what is in them."""
        if (now := stamp(model)) != self.stamp:
            self.stamp, self.known = now, {}
            self.away, self.level = self._choose(model)
        kept = [g for g in _geoms(model) if g not in self.away]
        names = {k: v for g in kept for k, v in self._needs(model, "geom", g).items()}
        sites = _sites(model)
        for i in sites:
            names |= self._needs(model, "site", i)
        text = scene_xml(
            model, kept, sites, {k: name for k, (name, _) in names.items()}
        )
        scene = text.encode()
        return {called("scene", scene, "xml"): scene, **dict(names.values())}

    def _needs(self, model, kind, i, level=None):
        """The meshes and pictures of a geom or a site, by name, each with its bytes."""
        level, needs = self.level if level is None else level, {}
        cell, wide = LEVELS[level]
        if kind == "geom" and model.geom_type[i] in _MESH:
            m = int(model.geom_dataid[i])
            needs["mesh", m] = (_mesh, m, cell, "msh")
        if (t := _picture(model, getattr(model, f"{kind}_matid")[i])) is not None:
            needs["texture", t] = (_texture, t, wide, "png")
        for (what, _), (make, number, size, end) in needs.items():
            if (what, number, size) not in self.known:
                data = make(model, number, size)
                self.known[what, number, size] = called(what, data, end), data
        return {k: self.known[k[0], n, size] for k, (_, n, size, _) in needs.items()}

    def _choose(self, model):
        """The geoms to leave out, and how coarse the others are.

        What moves is always kept. The meshes get coarser while it needs more than half of
        the budget, and up to ``FINE`` while there is no room for everything. The rest of
        the budget, or at least half of it, is for what is near to it. Nothing is taken
        from beyond the first thing that does not fit. Otherwise small parts of far things
        would hang in the air.
        """
        geoms, moves = _geoms(model), _moves(model)[model.geom_bodyid]
        first, others = ([g for g in geoms if moves[g] == so] for so in (True, False))

        def cost(some, paid=()):
            files = dict(
                file
                for g in some
                for file in self._needs(model, "geom", g, level).values()
            )
            own = sum(200 + 7 * len(_hill(model, g)[0]) for g in some)
            return own + sum(len(files[name]) for name in files.keys() - set(paid))

        for level in range(len(LEVELS)):
            used = cost(first)
            fits = level >= FINE or cost(geoms) <= self.budget
            if used <= self.budget / 2 and fits:
                break
        names = {
            name
            for g in first
            for name, _ in self._needs(model, "geom", g, level).values()
        }
        away, room, edge = set(), max(self.budget - used, self.budget / 2), np.inf
        for far, g in _by_distance(model, first, others):
            more = cost([g], names)
            if more > room or far > edge:
                edge = min(edge, far or np.inf)
                away.add(g)
                continue
            names |= {name for name, _ in self._needs(model, "geom", g, level).values()}
            room -= more
        return away, level


def called(what, data, end) -> str:
    """The name of a file, which tells what is in it: the same again is the same file."""
    return f"{what}-{hashlib.sha256(data).hexdigest()[:16]}.{end}"


def channels(model) -> list[dict]:
    """How the numbers of ``where`` belong to the scene, as ``episode.json`` wants it."""
    loose, found = _loose(model), []
    for j in _joints(model):
        if model.jnt_type[j] == _FREE:
            found.append(_free(model, model.jnt_bodyid[j]))
        else:
            name = _name(model, "joint", j)
            found.append({"kind": "joint", "mj": name, "col": f"qpos.{name}"})
    return found + [_free(model, b) for b in loose]


def columns(model):
    """What to read for ``channels``: places in ``qpos``, and bodies to take the pose of."""
    places = [
        model.jnt_qposadr[j] + i
        for j in _joints(model)
        for i in range(7 if model.jnt_type[j] == _FREE else 1)
    ]
    return places, _loose(model)


def where(data, places, loose):
    """Where everything is, as one row of numbers."""
    poses = np.hstack([data.xpos[loose], data.xquat[loose]])
    return np.concatenate([data.qpos[places], poses.ravel()]).astype(np.float32)


def looks(model) -> bytes:
    """What no joint changes, but a task may: colours, sizes, fixed places and lights."""
    head = model.vis.headlight
    colours = (head.ambient, head.diffuse, head.specular, np.array(head.active))
    return b"".join(
        array.tobytes()
        for array in (*(getattr(model, name) for name in _LOOKS), *colours)
    )


def stamp(model, *more) -> int:
    """Another number if a mesh or a picture is another one."""
    number = 0
    for name in (*_SOLID, *more):
        number = zlib.crc32(np.ascontiguousarray(getattr(model, name)), number)
    return number


def open_scene(file):
    """Raise an error if MuJoCo cannot open it.

    To open a scene, MuJoCo runs a step of it. The callbacks that a task has set in Python
    take no part. One that a C library has set itself cannot be read here, so it stays.
    """
    import mujoco

    kinds = [name[4:] for name in dir(mujoco) if name.startswith("set_mjcb_")]
    callbacks = {kind: getattr(mujoco, f"get_{kind}")() for kind in kinds}
    callbacks = {kind: call for kind, call in callbacks.items() if call is not None}
    try:
        for kind in callbacks:
            getattr(mujoco, f"set_{kind}")(None)
        mujoco.MjModel.from_xml_path(str(file))
    finally:
        for kind, callback in callbacks.items():
            getattr(mujoco, f"set_{kind}")(callback)


def not_shown(model) -> list[str]:
    """The kinds of things that the copy does not have."""
    found = ["soft"] if model.nflex + model.nskin else []
    ropes = model.wrap_type[model.tendon_adr] != 1  # not only a sum of joints
    if (ropes & (model.tendon_group < _GROUPS) & (model.tendon_rgba[:, 3] > 0)).any():
        found.append("tendons")
    return found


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


def at_rest(model):
    """Where everything is before a start, which is the same for all of them."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    return data


def _free(model, b):
    body = _name(model, "body", b)
    ends = ("x", "y", "z", "qw", "qx", "qy", "qz")
    cols = [f"qpos.{body}.{end}" for end in ends]
    return {"kind": "freejoint", "mj": body, "cols": cols}


def _needed(model):
    """For each body whether something on it or below it is drawn, or is a light."""
    needed = np.zeros(model.nbody, bool)
    needed[0] = True
    drawn = (model.geom_group < _GROUPS) & (model.geom_type < len(_TYPES))
    needed[model.geom_bodyid[drawn]] = True
    needed[model.site_bodyid[model.site_group < _GROUPS]] = True
    needed[model.light_bodyid] = True
    for b in range(model.nbody - 1, 0, -1):
        needed[model.body_parentid[b]] |= needed[b]
    return needed


def _loose(model):
    """The bodies that the view can only move freely: with a ball joint, or none at all."""
    balls = model.jnt_bodyid[model.jnt_type == _BALL]
    loose = {*balls.tolist(), *np.flatnonzero(model.body_mocapid >= 0).tolist()}
    needed = _needed(model)
    return sorted(b for b in loose if needed[b])


def _joints(model):
    """The other joints that move something in the picture."""
    loose, needed = set(_loose(model)), _needed(model)
    bodies = model.jnt_bodyid.tolist()
    return [j for j, b in enumerate(bodies) if needed[b] and b not in loose]


def _moves(model):
    """For each body whether it can move."""
    moves = (model.body_jntnum > 0) | (model.body_mocapid >= 0)
    for b in range(1, model.nbody):
        moves[b] |= moves[model.body_parentid[b]]
    return moves


def _geoms(model):
    """The geoms that are drawn. A start may hide some of them or show them again."""
    return [
        g
        for g in range(model.ngeom)
        if model.geom_group[g] < _GROUPS
        and model.geom_type[g] < len(_TYPES)
        and (model.geom_type[g] not in _MESH or _alpha(model, g) > 0)
    ]


def _alpha(model, g):
    own, material = model.geom_rgba[g], model.geom_matid[g]
    plain = material >= 0 and np.array_equal(own, _PLAIN)
    return (model.mat_rgba[material] if plain else own)[3]


def _sites(model):
    """The sites that are drawn, such as the mark of a goal."""
    shown = (model.site_group < _GROUPS) & (model.site_size[:, 0] > 0)
    return np.flatnonzero(shown).tolist()


def _by_distance(model, first, others):
    """The ``others`` with how far they are from the box around ``first``, near ones first."""
    data = at_rest(model)
    spots = [_corners(model, data, g) for g in first] or [np.zeros((1, 3))]
    spots = np.concatenate(spots)
    low, high = spots.min(0), spots.max(0)

    def away(g):
        own = _corners(model, data, g)
        gaps = [own - own.clip(low, high)]
        if model.geom_type[g] not in _MESH:  # the corners of a large floor are far away
            middle, half = _box(model, g)
            turned = data.geom_xmat[g].reshape(3, 3)
            near = (spots - data.geom_xpos[g]) @ turned - middle
            gaps.append(near - near.clip(-half, half))
        return float(min(np.linalg.norm(gap, axis=1).min() for gap in gaps))

    return sorted((away(g), g) for g in others)


def _corners(model, data, g):
    """Points on a geom in the world: the ones of its mesh, or of a box around it."""
    if model.geom_type[g] in _MESH:
        m = model.geom_dataid[g]
        at = model.mesh_vertadr[m]
        points = model.mesh_vert[at : at + model.mesh_vertnum[m]]
    else:
        middle, half = _box(model, g)
        signs = np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(-1, 3)
        points = middle + half * signs
    return points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]


def _box(model, g):
    """The middle and half the size of the box around a geom, in its own directions."""
    if model.geom_type[g] == _PLANE:  # a size of 0 means that it has no end
        wide, deep, _ = model.geom_size[g]
        return np.zeros(3), np.array([wide or 1e3, deep or 1e3, 0])
    return np.split(model.geom_aabb[g], 2)


def scene_xml(model, geoms, sites, files) -> str:
    """The scene with only these geoms and sites. ``files`` has the names of its files."""
    root = ET.Element("mujoco", model="scene")
    ET.SubElement(root, "compiler", angle="radian", autolimits="false")
    ET.SubElement(root, "option", gravity="0 0 0")
    light = ET.SubElement(ET.SubElement(root, "visual"), "headlight")
    light.set("active", str(int(model.vis.headlight.active)))
    for key in ("ambient", "diffuse", "specular"):
        light.set(key, _text(getattr(model.vis.headlight, key)))
    _assets(model, geoms, sites, files, ET.SubElement(root, "asset"))
    world = ET.SubElement(root, "worldbody")
    places, loose, needed = {0: world}, _loose(model), _needed(model)
    data = at_rest(model)
    for b in range(1, model.nbody):
        if not needed[b]:
            continue
        places[b] = ET.SubElement(
            world if b in loose else places[model.body_parentid[b]],
            "body",
            name=_name(model, "body", b),
            pos=_text((data.xpos if b in loose else model.body_pos)[b]),
            quat=_text((data.xquat if b in loose else model.body_quat)[b]),
        )
        # MuJoCo wants a mass for everything that moves. Nothing falls here.
        ET.SubElement(places[b], "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
        if b in loose:
            ET.SubElement(places[b], "freejoint")
    for j in _joints(model):
        _joint(model, j, places[model.jnt_bodyid[j]])
    for kind, some in (("geom", geoms), ("site", sites)):
        for i in some:
            _shape(model, kind, i, places[getattr(model, f"{kind}_bodyid")[i]])
    for i in range(model.nlight):
        if model.light_active[i]:
            fixed = model.light_mode[i] == 0
            light = _light(model, i, places[model.light_bodyid[i]] if fixed else world)
            if not fixed:  # it follows a body, and here it stays as at the start
                light.set("pos", _text(data.light_xpos[i]))
                light.set("dir", _text(data.light_xdir[i]))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def _assets(model, geoms, sites, files, assets):
    for (what, i), file in sorted(files.items()):
        made = ET.SubElement(assets, what, name=f"{what}{i}", file=file)
        if what == "mesh":
            made.set("inertia", "shell")
            continue
        made.set("nchannel", str(model.tex_nchannel[i]))
        made.set("type", "2d" if model.tex_type[i] == 0 else "cube")
        if model.tex_type[i] and model.tex_height[i] == 6 * model.tex_width[i]:
            made.attrib |= {"gridsize": "6 1", "gridlayout": "RLUDFB"}
    used = {_material(model, "geom", g) for g in geoms}
    used |= {_material(model, "site", i) for i in sites}
    for name, m, rgba in sorted(used - {None}):
        made = ET.SubElement(assets, "material", name=name)
        for key in ("emission", "specular", "shininess", "reflectance",
                    "metallic", "roughness", "texrepeat"):  # fmt: skip
            made.set(key, _text(getattr(model, f"mat_{key}")[m]))
        made.set("rgba", rgba)
        made.set("texuniform", "true" if model.mat_texuniform[m] else "false")
        if (t := _picture(model, m)) is not None:
            made.set("texture", f"texture{t}")
    for g in geoms:
        heights, size, _ = _hill(model, g)
        if len(heights):
            made = ET.SubElement(assets, "hfield", name=f"hfield{g}")
            made.set("nrow", str(len(heights)))
            made.set("ncol", str(len(heights[0])))
            made.set("size", _text(size))
            made.set("elevation", _text(heights.ravel()))


def _material(model, kind, i):
    """The name of the material of a geom or a site, its number, and its colour.

    A geom may have a colour of its own beside its material. MuJoCo takes that one, and the
    view takes the one of the material. So it gets a material with its colour.
    """
    m = int(getattr(model, f"{kind}_matid")[i])
    if m < 0:
        return None
    own = getattr(model, f"{kind}_rgba")[i]
    if np.array_equal(own, _PLAIN):
        return f"material{m}", m, _text(model.mat_rgba[m])
    return f"material{m} {_text(own)}", m, _text(own)


def _hill(model, g):
    """The heights of a terrain, its size, and how much higher it is than its geom.

    MuJoCo reads heights that go from 0 to 1. A file begins with the farthest row.
    """
    if model.geom_type[g] != _HFIELD:
        return (), None, 0
    h = model.geom_dataid[g]
    rows, cols = model.hfield_nrow[h], model.hfield_ncol[h]
    heights = model.hfield_data[model.hfield_adr[h] :][: rows * cols]
    low, size = heights.min(), model.hfield_size[h].copy()
    span, lift = np.ptp(heights) or 1, low * size[2]
    size[2] *= span
    return ((heights - low) / span).reshape(rows, cols)[::-1], size, lift


def _joint(model, j, body):
    kind = int(model.jnt_type[j])
    made = ET.SubElement(body, "joint", name=_name(model, "joint", j))
    made.set("type", ("free", "", "slide", "hinge")[kind])
    if kind >= _SLIDE:
        made.set("pos", _text(model.jnt_pos[j]))
        made.set("axis", _text(model.jnt_axis[j]))
        made.set("ref", _text(model.qpos0[model.jnt_qposadr[j]]))


def _shape(model, kind, i, body):
    """A geom, or a site as a geom, because the view draws no sites."""
    type_, pos, quat, size, rgba = (
        getattr(model, f"{kind}_{key}")[i]
        for key in ("type", "pos", "quat", "size", "rgba")
    )
    name = _TYPES[int(type_)]
    made = ET.SubElement(
        body, "geom", type=name, contype="0", conaffinity="0", mass="0"
    )
    made.set("quat", _text(quat))
    if name == "mesh":
        made.set("mesh", f"mesh{model.geom_dataid[i]}")
    elif name == "hfield":
        made.set("hfield", f"hfield{i}")
        w, x, y, z = quat
        up = np.array(
            [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
        )
        pos = pos + _hill(model, i)[2] * up
    else:
        made.set("size", _text(size))
    made.set("pos", _text(pos))
    if material := _material(model, kind, i):
        made.set("material", material[0])
    else:
        made.set("rgba", _text(rgba))


def _light(model, i, body):
    kind = ("spot", "directional", "point")[min(int(model.light_type[i]), 2)]
    made = ET.SubElement(body, "light", type=kind)
    made.set("castshadow", "true" if model.light_castshadow[i] else "false")
    for key in ("pos", "dir", "ambient", "diffuse", "specular", "attenuation", "cutoff",
                "exponent", "bulbradius", "intensity", "range"):  # fmt: skip
        made.set(key, _text(getattr(model, f"light_{key}")[i]))
    return made


def _name(model, kind, i):
    """The name of a body or a joint, or one that no other has."""
    named = getattr(model, kind)
    if name := named(i).name:
        return name
    taken, name = model.names.split(b"\0"), f"{kind}{i}"
    while name.encode() in taken:
        name += "_"
    return name


def _text(values):
    return " ".join(f"{v:.6g}" for v in np.atleast_1d(values))


def _picture(model, material):
    """The texture with the colours of a material."""
    if material < 0:
        return None
    # The places for a picture without a role, for its colours, and for these with alpha.
    found = [int(t) for t in model.mat_texid[material][[0, 1, 8]] if t >= 0]
    return found[0] if found else None


def _texture(model, t, wide=None) -> bytes:
    """A picture as PNG. Takes every second pixel, or fewer, if it is wider than ``wide``."""
    size = model.tex_height[t], model.tex_width[t], model.tex_nchannel[t]
    at, step = model.tex_adr[t], 1
    while wide and size[1] // step > wide and size[1] % (2 * step) == 0:
        step *= 2
    pixels = model.tex_data[at : at + np.prod(size)].reshape(size)
    return _png(pixels[::step, ::step])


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
