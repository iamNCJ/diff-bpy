# ShaderNodeOutputMaterial

**Material Output** — the surface sink. Status: implemented (sink).

The executor takes the socket feeding `Surface` as the graph output; this node
has no outputs and its forward is a no-op. `Volume` / `Displacement` /
`Thickness` inputs are not yet consumed.
