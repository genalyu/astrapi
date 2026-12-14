"""Avoid MuJoCo 3.1.6 leaking OBJ file handles on repeated LIBERO resets."""

from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree
from functools import lru_cache


@lru_cache(maxsize=128)
def _read_mesh(path, mtime, size):
    return path.read_bytes()


@contextmanager
def in_memory_meshes():
    import mujoco
    from robosuite.utils.binding_utils import MjSim

    if mujoco.__version__ != "3.1.6":
        yield
        return
    original = vars(MjSim)["from_xml_string"]

    def build(cls, xml):
        assets = {}
        for mesh in ElementTree.fromstring(xml).iter("mesh"):
            name = mesh.get("file", "")
            path = Path(name)
            if path.is_absolute() and path.suffix.lower() == ".obj":
                stat = path.stat()
                assets[name] = _read_mesh(path, stat.st_mtime_ns, stat.st_size)
        return cls(mujoco.MjModel.from_xml_string(xml, assets=assets))

    # LIBERO runs one simulation per process. Restore the upstream loader immediately.
    MjSim.from_xml_string = classmethod(build)
    try:
        yield
    finally:
        MjSim.from_xml_string = original
