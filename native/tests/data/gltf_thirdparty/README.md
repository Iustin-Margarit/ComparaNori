# Third-party glTF test files (BL-031, BL-055)

Copied unchanged from the [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
repository (`main` branch, `Models/SimpleMeshes/glTF-Embedded/`, fetched 2026-12-07). The model
files are CC0-1.0 (see `LICENSE.md`, also copied unchanged). They were written by another author,
not by our writer (AGENTS §2a #8):

| File | Producer | Content |
|---|---|---|
| `SimpleMeshes.gltf` | Marco Hutter (glTF tutorial sample) | One indexed triangle (UNSIGNED_SHORT indices, POSITION + NORMAL in one strided buffer view, base64 `data:` buffer), instanced by two root nodes; the second has `"translation": [1, 0, 0]` |

Used by `native/tests/test_glb_bl031.cpp`.
