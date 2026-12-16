# Third-party PLY test files (H-31)

Copied unchanged from the `models/` folder of [trimesh](https://github.com/mikedh/trimesh)
(`main` branch, fetched 2026-12-06), MIT licence (see `LICENSE.md`). They were produced by other
tools, not by our writer (AGENTS §2a #8):

| File | Producer | Format | Vertices | Faces |
|---|---|---|---|---|
| `points_ascii.ply` | trimesh | ascii, no face element | 5 | — |
| `points_bin.ply` | MeshLab (VCGLIB) | binary LE | 5 | 0 |
| `points_emptyascii.ply` | MeshLab (VCGLIB) | ascii | 12 | 0 |
| `points_emptyface.ply` | trimesh | ascii | 1,024 | 0 |
| `tet.ply` | trimesh | binary LE | 4 | 4 |
| `plane_tri.ply` | Blender 2.82 | ascii, normals + UV | 4 | 2 |
| `cube_blender_uv.ply` | Blender 2.82 | ascii, quads, normals + UV | 24 | 6 |
| `cube_blender_uv_meshlab.ply` | MeshLab (VCGLIB) | binary LE, UV | 24 | 12 |
| `multi.ply` | Blender 4.3 | ascii, one quad, UV + RGB | 4 | 1 |
| `tet_big_endian.ply` | [plyfile](https://github.com/dranjan/python-plyfile) 1.x (GPL-3.0 tool; the file is our own geometry, written by it on 2026-12-10) | binary BE, RGB + `short` | 4 | 4 |
| `tet_face_props_be.ply`, `tet_face_props_ascii.ply` | plyfile, as above | binary BE / ascii; `uchar intensity` before the index list, a float list after it, one quad | 4 | 4 |

Used by `native/tests/test_ply_h31.cpp`.
