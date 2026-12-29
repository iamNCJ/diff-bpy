# ShaderNodeOutputAOV

**Status:** implemented (sink)

**Category:** Output

The AOV Output node writes a named auxiliary value into a render pass
(Arbitrary Output Variable). It is a terminal sink: it accepts `Color` and
`Value` inputs but has no output sockets.

diff-bpy does not yet produce AOV passes, so this node is a no-op that returns
an empty mapping `{}`, identical in behaviour to `ShaderNodeOutputMaterial`.

## Input -> closure mapping

| Input | Type   | Effect      |
|-------|--------|-------------|
| Color | vec3  | ignored (no AOV pass emitted) |
| Value | scalar | ignored (no AOV pass emitted) |

**Outputs:** none (sink)

**forward:** returns `{}`

## Alignment caveat

There is no surface closure or rendered output for this node, so no
full-shading alignment or gradient test applies.
