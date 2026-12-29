"""Gallery cases for ShaderNodeFloatCurve (value-preview).

Authored. The Float Curve node maps a scalar ``Value`` through an auto-handle
bezier curve, then blends toward the original by ``Factor``:
``lerp(Value, curve(Value), Factor)``. We drive ``Value`` with a TexCoord
``Generated`` X-channel ramp (0->1 across the plane) so the whole curve is swept
spatially, and vary the curve shape / ``Factor`` per case. The 2-point default
reduces to identity; the 3-point cases exercise the genuinely curved bezier.
"""

MODE = "preview"


def _curve(points):
    """build_fn factory: ``points`` is a list of (x, y) control points."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        fc = nt.nodes.new("ShaderNodeFloatCurve")
        cv = fc.mapping.curves[0]
        cv.points[0].location = points[0]
        cv.points[-1].location = points[-1]
        for x, y in points[1:-1]:
            cv.points.new(x, y)
        fc.mapping.update()
        nt.links.new(sep.outputs["X"], fc.inputs["Value"])
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(fc.outputs["Value"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


def _with_factor(points, factor):
    base = _curve(points)

    def build(nt):
        base(nt)
        fc = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeFloatCurve")
        fc.inputs["Factor"].default_value = factor
    return build


def _with_extend(points, extend):
    base = _curve(points)

    def build(nt):
        base(nt)
        fc = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeFloatCurve")
        fc.mapping.extend = extend
        fc.mapping.update()
    return build


CASES = [
    ("identity", _curve([(0.0, 0.0), (1.0, 1.0)])),
    ("steeper line", _curve([(0.0, 0.2), (1.0, 0.8)])),
    ("s-curve", _curve([(0.0, 0.0), (0.5, 0.9), (1.0, 1.0)])),
    ("s-curve factor=0.5", _with_factor([(0.0, 0.0), (0.5, 0.9), (1.0, 1.0)], 0.5)),
    # HORIZONTAL extend: points span only [0.25,0.75] so the Generated ramp sweeps
    # into both flat tails (the curve holds the endpoint y instead of extrapolating).
    ("horizontal extend", _with_extend([(0.25, 0.2), (0.75, 0.8)], "HORIZONTAL")),
]
