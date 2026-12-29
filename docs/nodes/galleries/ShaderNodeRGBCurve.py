"""Gallery cases for ShaderNodeRGBCurve (value-preview).

Applies the combined "C" curve (index 3) then the per-channel R/G/B curves
(indices 0/1/2), blended back by Fac. The control points are the differentiable
parameters; each case reshapes a curve (the visually-salient knob) by moving its
interior/endpoint points away from the identity. A TexCoord 'Generated' gradient
feeds Color so the remap is visible across the plane; preview through
Emission -> Material Output.
"""

MODE = "preview"


def _shape(curve, points):
    """Set ``curve``'s control points to ``points`` (list of (x, y))."""
    # The default curve has exactly two endpoints; move them and add interior
    # points so the mapping bends away from the identity line.
    while len(curve.points) < len(points):
        curve.points.new(0.5, 0.5)
    for pt, (x, y) in zip(curve.points, points):
        pt.location = (x, y)


def _case(curve_index, points, extend="EXTRAPOLATED"):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeRGBCurve")
        _shape(n.mapping.curves[curve_index], points)
        n.mapping.extend = extend
        n.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], n.inputs["Color"])
        nt.links.new(n.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("identity", _case(3, [(0.0, 0.0), (1.0, 1.0)])),
    ("combined s-curve", _case(3, [(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)])),
    ("combined inverted", _case(3, [(0.0, 1.0), (1.0, 0.0)])),
    ("red lifted", _case(0, [(0.0, 0.3), (1.0, 1.0)])),
    ("blue darkened", _case(2, [(0.0, 0.0), (1.0, 0.6)])),
    # HORIZONTAL extend on the combined curve: points span only [0.25,0.75], so the
    # Generated ramp sweeps into both flat tails (endpoint y held, not extrapolated).
    ("combined horizontal extend", _case(3, [(0.25, 0.2), (0.75, 0.8)], extend="HORIZONTAL")),
]
