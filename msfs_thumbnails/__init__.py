import os, tempfile, time
import bpy
import numpy as np
from mathutils import Matrix, Vector
from . import studio

# name: (size, widest and tallest share of the picture the aircraft may fill, side view)
SHOTS = {
    "thumbnail": ((720, 344), (.722, .60), False),
    "thumbnail_button": ((830, 260), (.565, .70), False),
    "thumbnail_popup": ((1400, 1400), (.702, .70), False),
    "thumbnail_side": ((930, 340), (.720, .60), True),
    "thumbnail_small": ((600, 216), (.650, .70), False),
}
TURN = {"-Y": 0, "X": 90, "Y": 180, "-X": 270}


def tone(x):
    x = x / (1 + .7 * x)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def background(w, h):
    x, y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, (np.arange(h) + .5) / h * 2 - 1)
    poly = lambda n: np.stack([x ** i * y ** j for i in range(n + 1) for j in range(n + 1 - i)], -1)
    floor = (1 / (1 + np.exp(-(y + .02) / .035)))[..., None]
    return np.exp(np.concatenate([poly(4) * (1 - floor), poly(3) * floor], -1) @ np.array(studio.BACK).T)


def sky(rows, turn):
    """The fill light as a small panorama."""
    i = np.arange(48) + .5
    up, round_ = np.arccos(1 - i / 24), np.pi * (1 + 5 ** .5) * i
    d = np.stack([np.cos(round_) * np.sin(up), np.sin(round_) * np.sin(up), np.cos(up)], -1) @ np.array(turn.to_3x3()).T
    v, u = np.mgrid[:64, :128]
    el, az = ((v + .5) / 64 - .5) * np.pi, -((u + .5) / 128 - .5) * 2 * np.pi
    p = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], -1)
    k = 5.  # softness
    return np.exp(k * (p @ d.T - 1)) * k / (2 * np.pi) @ np.array(rows) * 1.2


def points(objects, deps):
    out = []
    for o in objects:
        e = o.evaluated_get(deps)
        try:
            m = e.to_mesh()
        except RuntimeError:
            continue
        if m and m.vertices:
            v = np.empty(len(m.vertices) * 3, "f4")
            m.vertices.foreach_get("co", v)
            M = np.array(e.matrix_world)
            out.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        e.to_mesh_clear()
    return np.concatenate(out) if out else None


def make(context, folder, nose, selected, progress=lambda i: None):
    objects = [o for o in (context.selected_objects if selected else context.visible_objects)
               if o.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"} and not o.hide_render and o.display_type not in {"WIRE", "BOUNDS"}]
    P = points(objects, context.evaluated_depsgraph_get())
    if P is None:
        raise RuntimeError("No aircraft to photograph. Show it, or select it.")
    turn = Matrix.Rotation(np.radians(TURN[nose]), 4, "Z")
    lo, hi = P.min(0), P.max(0)
    mid, size = Vector((lo + hi) / 2), float((hi - lo)[:2].max())
    made, tmp = [], tempfile.mkdtemp()
    new = lambda coll, *a, **k: made.append((coll, coll.new(*a, **k))) or made[-1][1]
    try:
        s = new(bpy.data.scenes, "MSFS Thumbnails")
        for o in objects:
            s.collection.objects.link(o)
        r, c = s.render, s.cycles
        r.engine, r.film_transparent, r.use_persistent_data, r.resolution_percentage = "CYCLES", True, True, 100
        r.use_compositing = r.use_sequencer = False
        r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "OPEN_EXR", "RGBA", "32"
        c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = 64, True, 6, 4
        c.diffuse_bounces = c.glossy_bounces = 0  # in the sim parts do not light or mirror each other
        prefs = context.preferences.addons.get("cycles")
        if prefs and prefs.preferences.compute_device_type != "NONE":
            c.device = "GPU"

        sun = new(bpy.data.lights, "MSFS Sun", "SUN")
        sun.angle, sun.color = np.radians(.5), [x / studio.SUN[0] for x in studio.SUN]
        so = new(bpy.data.objects, "MSFS Sun", sun)
        so.matrix_world = (turn @ Vector(studio.SUN_DIR)).to_track_quat("Z", "Y").to_matrix().to_4x4()
        cam = new(bpy.data.cameras, "MSFS Camera")
        co = new(bpy.data.objects, "MSFS Camera", cam)
        cam.sensor_fit, cam.sensor_width, cam.clip_start, cam.clip_end = "HORIZONTAL", 36, size / 1000, size * 100
        plane = new(bpy.data.meshes, "MSFS Floor")
        g = size * 40
        plane.from_pydata([(mid.x + x * g, mid.y + y * g, lo[2]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [], [(0, 1, 2, 3)])
        floor = new(bpy.data.objects, "MSFS Floor", plane)
        floor.is_shadow_catcher = True
        for o in (so, co, floor):
            s.collection.objects.link(o)
        s.camera = co

        skies = []
        for rows in (studio.FRONT, studio.SIDE):
            w = new(bpy.data.worlds, "MSFS Studio")
            w.use_nodes = True
            t = w.node_tree
            t.nodes.clear()
            img = new(bpy.data.images, "MSFS Studio", 128, 64, float_buffer=True)
            img.colorspace_settings.name = "Non-Color"
            img.pixels.foreach_set(np.dstack([sky(rows, turn), np.ones((64, 128))]).astype("f4").ravel())
            img.update()
            env, bg, out = (t.nodes.new("ShaderNode" + n) for n in ("TexEnvironment", "Background", "OutputWorld"))
            env.image = img
            t.links.new(env.outputs[0], bg.inputs[0])
            t.links.new(bg.outputs[0], out.inputs[0])
            skies.append(w)

        for i, (name, ((w, h), share, side)) in enumerate(SHOTS.items()):
            progress(i)
            look = turn @ (Vector((1, 0, 0)) if side else Vector((.335, .941, -.039)))
            at = mid + turn @ (Vector((-2.75, 0, 0)) if side else Vector((-.634, -1.729, .034))) * size
            q = look.to_track_quat("-Z", "Y").to_matrix()
            co.matrix_world = Matrix.Translation(at) @ q.to_4x4()
            v = (P - np.array(at)) @ np.array(q)
            x, y = v[:, 0] / -v[:, 2], v[:, 1] / -v[:, 2]
            f = min(share[0] / np.ptp(x), share[1] * h / w / np.ptp(y))
            cam.lens = 36 * f
            cam.shift_x, cam.shift_y = f * (x.min() + x.max()) / 2, f * (y.min() + y.max()) / 2
            s.world, sun.energy = skies[side], studio.SUN[0] * (.5 if side else 1)
            floor.hide_render = name != "thumbnail"
            r.resolution_x, r.resolution_y, r.filepath = w, h, os.path.join(tmp, name + ".exr")
            bpy.ops.render.render(write_still=True, scene=s.name)

            e = bpy.data.images.load(r.filepath)
            e.colorspace_settings.name = "Non-Color"
            a = np.empty(w * h * 4, "f4")
            e.pixels.foreach_get(a)
            bpy.data.images.remove(e)
            a = a.reshape(h, w, 4)
            al = np.clip(a[..., 3:], 0, 1)
            if name == "thumbnail":
                a, al = tone(a[..., :3] + background(w, h)[::-1] * (1 - al)), np.ones_like(al)
            else:
                a = tone(a[..., :3] / np.maximum(al, 1e-4)) * (al > 0)
            p = bpy.data.images.new(name, w, h, alpha=True)
            p.alpha_mode = "STRAIGHT"
            p.pixels.foreach_set(np.clip(np.dstack([a, al]), 0, 1).astype("f4").ravel())
            p.file_format, p.filepath_raw = "PNG", os.path.join(folder, name + ".png")
            p.save()
            bpy.data.images.remove(p)
            os.remove(r.filepath)
    finally:
        for coll, x in reversed(made):
            coll.remove(x)
        os.rmdir(tmp) if not os.listdir(tmp) else None


class MSFS_OT_thumbnails(bpy.types.Operator):
    bl_idname = "render.msfs_thumbnails"
    bl_label = "Make thumbnails"
    bl_description = "Render the five MSFS 2024 thumbnails of the visible aircraft"

    def folder(self, context):
        return bpy.path.abspath(context.scene.msfs_thumbnails.folder)

    def invoke(self, context, event):
        if any(os.path.exists(os.path.join(self.folder(context), n + ".png")) for n in SHOTS):
            return context.window_manager.invoke_confirm(self, event, message="Replace the thumbnails in this folder?")
        return self.execute(context)

    def execute(self, context):
        p, folder, t = context.scene.msfs_thumbnails, self.folder(context), time.time()
        if not os.path.isabs(folder) or folder.startswith("//"):
            self.report({"ERROR"}, "Save the .blend first, or pick a folder")
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, len(SHOTS))
        try:
            os.makedirs(folder, exist_ok=True)
            make(context, folder, p.nose, p.selected, wm.progress_update)
        except (RuntimeError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        self.report({"INFO"}, f"5 thumbnails in {time.time() - t:.0f} s: {folder}")
        return {"FINISHED"}


class MSFS_PT_thumbnails(bpy.types.Panel):
    bl_label = "MSFS Thumbnails"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "MSFS"

    def draw(self, context):
        p, l = context.scene.msfs_thumbnails, self.layout
        l.use_property_split = True
        l.prop(p, "folder")
        l.prop(p, "nose")
        l.prop(p, "selected")
        l.operator("render.msfs_thumbnails", icon="RENDER_STILL")


class MSFS_thumbnails(bpy.types.PropertyGroup):
    folder: bpy.props.StringProperty(name="Folder", subtype="DIR_PATH", default="//thumbnail", description="Your livery's thumbnail folder")
    nose: bpy.props.EnumProperty(name="Nose", items=[(k, k, "") for k in TURN], default="-Y", description="Where the nose points")
    selected: bpy.props.BoolProperty(name="Selected only", description="Leave everything else out of the picture")


classes = MSFS_thumbnails, MSFS_OT_thumbnails, MSFS_PT_thumbnails


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.msfs_thumbnails = bpy.props.PointerProperty(type=MSFS_thumbnails)


def unregister():
    del bpy.types.Scene.msfs_thumbnails
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
