"""Tests for the opt-in capture-rig fidelity knobs on ``make_plane_context``.

``make_plane_context(perspective_view=..., generated_object_size=...)`` lets
consumers replicate perspective capture rigs (e.g. the Cycles-gap rig: a PERSP
camera at (0, 0, 6) with a 37-degree horizontal fov over a 12-unit tiled plane,
of which the camera sees a ~4.015-unit footprint):

* ``perspective_view=True`` builds per-pixel view vectors toward the pinhole at
  ``(0, 0, scene.camera_z)`` instead of the constant orthographic ``+Z`` (the
  normal stays +Z -- the plane is flat).
* ``generated_object_size`` maps Generated coordinates over an object bbox of
  that world size centered at the origin (Blender's convention on such rigs)
  instead of spanning the rendered footprint; z stays at the degenerate-axis
  0.5.

Both are strictly opt-in -- passing them at their defaults must be bit-for-bit
identical to not passing them (the EEVEE-canonical orthographic scene with
footprint-spanning Generated stays the default). Pure torch throughout.
"""

import dataclasses

import torch

from diff_bpy.nodes._context import make_plane_context
from diff_bpy.nodes.fresnel import fresnel
from diff_bpy.nodes.layer_weight import layer_weight
from diff_bpy.scene import CanonicalScene

RES = 16
# The capture rig: pinhole at z=6 whose 37-degree horizontal fov sees a
# footprint of 2 * 6 * tan(18.5 deg) ~ 4.0151 world units of the 12-unit plane.
RIG = CanonicalScene(camera_z=6.0, plane_size=4.0151)


# --------------------------------------------------------------------------- #
# (a) defaults are strictly opt-in: bit-identical with/without the kwargs
# --------------------------------------------------------------------------- #
def test_default_kwargs_bit_identical():
    plain = make_plane_context(res=RES)
    explicit = make_plane_context(
        res=RES, perspective_view=False, generated_object_size=None)
    for field in dataclasses.fields(type(plain)):
        a = getattr(plain, field.name)
        b = getattr(explicit, field.name)
        if torch.is_tensor(a):
            assert torch.equal(a, b), field.name
        else:
            assert a == b, field.name


# --------------------------------------------------------------------------- #
# (b) perspective_view=True: unit-norm per-pixel view toward the pinhole
# --------------------------------------------------------------------------- #
def test_perspective_view_unit_norm_and_directions():
    ctx = make_plane_context(res=RES, scene=RIG, perspective_view=True)

    # Every view vector is unit-norm, in the ctx dtype.
    norms = torch.linalg.vector_norm(ctx.view, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
    assert ctx.view.dtype == torch.float32

    # The pixel nearest the optical axis looks ~straight up (+Z); it is exactly
    # +Z only at u=v=0.5, which falls between pixel centers at even res.
    coords = (torch.arange(RES) + 0.5) / RES
    i = int((coords - 0.5).abs().argmin())
    center_view = ctx.view[i, i]
    assert float(center_view[2]) > 0.999
    assert float(center_view[:2].abs().max()) < 0.05

    # A corner pixel matches the hand-computed normalize(camera_pos - position).
    camera_pos = torch.tensor([0.0, 0.0, RIG.camera_z])
    expected = camera_pos - ctx.position[0, 0]
    expected = expected / expected.norm()
    assert torch.allclose(ctx.view[0, 0], expected, atol=1e-6)

    # The geometric normal stays the flat plane's +Z.
    flat_z = torch.zeros(RES, RES, 3)
    flat_z[..., 2] = 1.0
    assert torch.equal(ctx.normal, flat_z)


def test_perspective_view_dtype_follows_context():
    ctx = make_plane_context(res=8, dtype=torch.float64, perspective_view=True)
    assert ctx.view.dtype == torch.float64
    norms = torch.linalg.vector_norm(ctx.view, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-12)


def test_perspective_view_rig_edge_tilt():
    # The rig's 37-degree horizontal fov puts the frame-edge horizontal view
    # tilt at 18.5 degrees; pixel centers sit half a pixel inside the edge, so
    # the maximum per-axis tilt lands just below that (~18.2 deg at res=64).
    # (The diagonal corner tilt is larger, ~25 deg -- the 18-19 deg figure is
    # the horizontal frame-edge tilt the rig's fov defines.)
    ctx = make_plane_context(res=64, scene=RIG, perspective_view=True)
    tilt_x = torch.rad2deg(torch.atan2(ctx.view[..., 0].abs(), ctx.view[..., 2]))
    max_tilt = float(tilt_x.max())
    assert 18.0 <= max_tilt <= 19.0


# --------------------------------------------------------------------------- #
# (c) generated_object_size: Generated spans the object bbox, not the footprint
# --------------------------------------------------------------------------- #
def test_generated_object_size_maps_bbox():
    res = 64
    base = make_plane_context(res=res, scene=RIG)
    ctx = make_plane_context(res=res, scene=RIG, generated_object_size=12.0)

    # A ~4.015-unit footprint centered on a 12-unit bbox covers ~[1/3, 2/3]
    # (pixel centers sit half a pixel inside the exact footprint bounds).
    for axis in (0, 1):
        g = ctx.generated[..., axis]
        assert abs(float(g.min()) - 1.0 / 3.0) < 5e-3
        assert abs(float(g.max()) - 2.0 / 3.0) < 5e-3
    # Degenerate bbox axis rule: the flat plane's z maps to exactly 0.5.
    assert torch.all(ctx.generated[..., 2] == 0.5)
    # uv and the world-space fields are untouched by the Generated remap.
    assert torch.equal(ctx.uv, base.uv)
    assert torch.equal(ctx.object, base.object)
    assert torch.equal(ctx.position, base.position)
    assert torch.equal(ctx.view, base.view)
    assert torch.equal(ctx.normal, base.normal)


# --------------------------------------------------------------------------- #
# (d) downstream sanity: view-dependent node forwards see the perspective view
# --------------------------------------------------------------------------- #
def test_downstream_consumers_see_the_perspective_view():
    ortho = make_plane_context(res=RES, scene=RIG)
    persp = make_plane_context(res=RES, scene=RIG, perspective_view=True)

    # Layer Weight's Facing is exactly 0 under the orthographic view (the plane
    # faces the camera everywhere) and strictly positive off-axis under the
    # perspective view (~1 - cos(17.4 deg) ~ 0.046 at this res's frame edge).
    blend = torch.full((1,), 0.5)
    facing_ortho = layer_weight({"Blend": blend}, {}, ortho)["Facing"]
    facing_persp = layer_weight({"Blend": blend}, {}, persp)["Facing"]
    assert torch.all(facing_ortho == 0.0)
    assert float(facing_persp.max()) > 0.01
    assert not torch.equal(facing_ortho, facing_persp)

    # Fresnel sits at the normal-incidence ((1.5-1)/(1.5+1))^2 = 0.04 under the
    # orthographic view and rises off-axis under the perspective view.
    ior = torch.full((1,), 1.5)
    fac_ortho = fresnel({"IOR": ior}, {}, ortho)["Fac"]
    fac_persp = fresnel({"IOR": ior}, {}, persp)["Fac"]
    assert torch.allclose(fac_ortho, torch.full_like(fac_ortho, 0.04), atol=1e-6)
    assert float((fac_persp - fac_ortho).max()) > 1e-4
