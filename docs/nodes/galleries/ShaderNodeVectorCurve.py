"""Gallery cases for ShaderNodeVectorCurve (value-preview).

Vector Curves applies a per-component X/Y/Z curve to the input vector, then
blends with the input by ``Factor``. We feed the TexCoord ``Generated`` gradient
into ``Vector`` and edit the per-axis curve control points (the differentiable
``mapping.curves[].points[].location`` params), previewing the remapped vector
through Emission. Cases span the default identity, an inverted X curve, and a
contrast (steepened) curve on every axis.
"""

MODE = "preview"


def _identity(build):
    """No curve edits -> the default 2-point identity on each axis."""
    return build


def _invert_x(curve):
    """Map x: 0->1, 1->0 (flip the gradient on the X channel)."""
    curve.points[0].location = (0.0, 1.0)
    curve.points[1].location = (1.0, 0.0)


def _contrast(curve):
    """Steepen the middle of the curve into a soft S (more contrast)."""
    curve.points[0].location = (0.0, 0.0)
    curve.points[1].location = (1.0, 1.0)
    mid = curve.points.new(0.5, 0.5)  # noqa: F841 (anchors the spline)
    curve.points.new(0.25, 0.12)
    curve.points.new(0.75, 0.88)


def _tails(curve):
    """Move the endpoints inside (0,1) so the extend mode governs the tails."""
    curve.points[0].location = (0.25, 0.2)
    curve.points[1].location = (0.75, 0.8)


def _case(edit=None, axes=(0, 1, 2), extend="EXTRAPOLATED"):
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        vc = nt.nodes.new("ShaderNodeVectorCurve")
        vc.mapping.initialize()
        vc.mapping.extend = extend
        if edit is not None:
            for a in axes:
                edit(vc.mapping.curves[a])
        vc.mapping.update()
        em = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], vc.inputs["Vector"])
        nt.links.new(vc.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return build


CASES = [
    ("identity", _case()),
    ("invert X", _case(edit=_invert_x, axes=(0,))),
    ("contrast all", _case(edit=_contrast, axes=(0, 1, 2))),
    # HORIZONTAL extend: endpoints inside (0,1) on every axis, so the Generated
    # ramp sweeps into the flat tails (endpoint value held, not extrapolated).
    ("horizontal extend", _case(edit=_tails, axes=(0, 1, 2), extend="HORIZONTAL")),
]
