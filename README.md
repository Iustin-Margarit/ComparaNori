<div align="center">

# ComparaNori

**A fast desktop studio for 3D point clouds and meshes**
<br />
*Open, clean, align, compare and measure scans from a few thousand to a billion points.*

<p>
  <a href="https://github.com/Iustin-Margarit/ComparaNori/releases/latest"><img src="https://img.shields.io/github/v/release/Iustin-Margarit/ComparaNori?style=flat-square&logo=github&label=Release&color=f59e0b" alt="Latest release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%20x64-0ea5e9?style=flat-square&logo=windows" alt="Windows x64" />
  <img src="https://img.shields.io/badge/C%2B%2B20-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20" />
  <img src="https://img.shields.io/badge/WebGPU-005A9C?style=flat-square&logo=webgpu&logoColor=white" alt="WebGPU" />
  <img src="https://img.shields.io/badge/Electron-47848F?style=flat-square&logo=electron&logoColor=white" alt="Electron" />
  <img src="https://img.shields.io/badge/React%2019-20232a?style=flat-square&logo=react&logoColor=61DAFB" alt="React 19" />
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
</p>

<p>
  <a href="https://github.com/Iustin-Margarit/ComparaNori/releases/latest"><strong>Download for Windows</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#features">Features</a>
  &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a>
  &nbsp;&middot;&nbsp;
  <a href="#formats-and-tools">Formats and tools</a>
  &nbsp;&middot;&nbsp;
  <a href="#build-from-source">Build</a>
</p>

<img src="docs/screenshots/workspace-dark.png" alt="ComparaNori with an airborne laser scan of a stadium and the Histogram panel" width="100%" />

</div>

## Features

- **Made for big scans.** Files larger than your memory are streamed from disk. Tested with up to 1 billion points on a laptop with 16 GB of RAM and a 4 GB graphics card.
- **Fast.** The engine is written in C++20 with SIMD and uses all CPU cores. See the [benchmarks](#benchmarks) against CloudCompare.
- **Works on old PCs too.** It needs only an x86-64 CPU and a WebGL 2 graphics card, and uses AVX2 and WebGPU where they exist.
- **Precise with real-world coordinates.** Large UTM coordinates keep their full precision while you view, pick, align, compare and export.
- **Safe to try things.** Edits can be undone, long jobs show real progress and can be cancelled, and a crash of the engine does not close the app.
- **Easy to learn.** A short tutorial on the first start, a searchable offline guide (`F1`), and a command box (`Ctrl+K`) where you can say what you want in plain English or Romanian.
- **Pipelines.** Line up steps such as clean, ground, normals, ICP and compare, run them together, then change one setting and rerun only what depends on it.
- **Videos.** Pick a few views and export a smooth flight through them, up to 4K at 60 fps.
- **Looks the way you like.** Nine dark and light themes and any accent color you want.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/workspace-light-gis.png" alt="A scan colored by height with its elevation model, in the Studio Light theme" />
      <br />
      <sub><strong>Terrain:</strong> colors by height and a shaded elevation model</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/user-guide.png" alt="The built-in user guide" />
      <br />
      <sub><strong>User guide:</strong> offline and searchable, press <code>F1</code></sub>
    </td>
  </tr>
</table>

## Download

Get the latest version from **[Releases](https://github.com/Iustin-Margarit/ComparaNori/releases/latest)** (Windows 10 / 11, 64-bit):

| File | What it is |
| :--- | :--------- |
| `ComparaNori-1.0.0-setup-x64.exe` | Installer (recommended, starts faster) |
| `ComparaNori-1.0.0-portable-x64.exe` | One file, nothing to install |
| `SHA256SUMS.txt` | Checksums of both files |

> **"Windows protected your PC"?** The app is not signed with a paid certificate, so Windows may warn you the first time. Compare the checksum, then click **More info → Run anyway**:
>
> ```powershell
> Get-FileHash .\ComparaNori-1.0.0-setup-x64.exe -Algorithm SHA256
> ```

### System requirements

| | Minimum | Recommended |
| :- | :------ | :---------- |
| **CPU** | Any 64-bit x86 CPU | Several cores, with AVX2 |
| **RAM** | 4 to 8 GB | 16 GB |
| **Graphics** | WebGL 2 | WebGPU, 4 GB of video memory |

Nothing else has to be installed.

## Benchmarks

ComparaNori against CloudCompare 2.13.2 (command line) on public data sets, on a laptop with an AMD Ryzen 5 6600H, an NVIDIA RTX 3050 Laptop (4 GB) and 16 GB of RAM. Measured in December 2026.

| Operation | Data set | CloudCompare | ComparaNori | Faster |
| :-------- | :------- | -----------: | ----------: | -----: |
| Open LAZ | Autzen, 10.65M points | 4.80 s | **0.90 s** | 5.3&times; |
| Open E57 | Station018, 4.07M points | 1.24 s | **0.56 s** | 2.2&times; |
| Remove outliers (SOR, k = 6, 1&sigma;) | Autzen, 10.65M points | 5.70 s | **1.27 s** | 4.5&times; |
| Normals (r = 0.1 m, oriented) | Station018, 4.07M points | 27.6 s | **9.75 s** | 2.8&times; |
| Find ground (CSF, 2 m cloth) | Autzen, 10.65M points | 279–293 s | **13.7 s** | 20&times; |
| Cloud to cloud (C2C) | ICP pair, 199k → 138k points | 0.85 s | **0.44 s** | 1.9&times; |
| Cloud to mesh (signed C2M) | Stanford Bunny, 40k points → 69k triangles | 0.57 s | **0.006 s** | 93&times; |
| M3C2 (D = d = 0.5) | ICP pair, 199k → 138k points | 20.81 s | **6.35 s** | 3.3&times; |
| Rasterize (1 m) | Autzen, 10.65M points | 19.32 s | **3.38 s** | 5.7&times; |
| 2.5D volume (1 m) | Stadium, 694k points | 0.06 s | **0.015 s** | 4&times; |

The results were compared too: point counts and the C2C mean and spread are the same, C2M agrees to 5 decimals, SOR to 0.03 % and the volume to 0.036 %.

Clouds of 500 million and 1 billion points move at 60 frames per second (90 % of the frames take 14.4 ms or less) with less than 1.2 GB of video memory. A saved 100-million-point `.cnori` file shows its first picture in under 50 ms.

## Formats and tools

| | |
| :- | :- |
| **Open** | LAS / LAZ, E57 (several scans with their positions), PLY, PTX, PTS, PCD, XYZ / CSV / TXT, OBJ, STL, glTF / GLB, DXF, Shapefile, `.cnori` |
| **Save** | LAS / LAZ, E57, PLY, PCD, XYZ, OBJ, STL, GLB, GeoTIFF, contours as DXF, Shapefile or CSV, whole projects as one `.cnoriproj` file, recipes as `.cnori-pipe` files |
| **View and measure** | Point picking and labels, distance, angle, area, elevation profiles, clipping box, repeated slices, pictures up to 4&times; size |
| **Edit** | Polygon, rectangle, lasso and 3D brush selection, move / rotate / scale, 4&times;4 matrix |
| **Process** | Subsampling, outlier and noise filters, duplicates, normals, 17 geometric features, connected components, region growing, histogram, field calculator |
| **Align and compare** | Matching by target ID, point pairs, point-to-point and point-to-plane ICP, C2C, signed C2M, M3C2 with uncertainty |
| **Terrain and surfaces** | Ground (CSF), elevation models, hillshade, contours, cut / fill volume, Delaunay and Poisson meshes, planes, spheres, cylinders, cones and tori, facets |

<details>
<summary><strong>Keyboard shortcuts</strong></summary>

<br />

| Shortcut | Action |
| :------- | :----- |
| `Ctrl+O` / `Ctrl+S` | Open files or a project / Save the selection |
| `Ctrl+Shift+S` | Save everything as one project |
| `Ctrl+N` | New empty scene |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+K` | Find a tool, or say what to do |
| `Ctrl+T` | Apply a 4&times;4 transformation |
| `F1` / `Ctrl+,` | User guide / Settings |
| `F` / `P` / `H` | Fit the view / Perspective or orthographic / Hide or show |
| `1` to `6` | Iso, top, front, right, left and back view |
| `W A S D`, `Q E` | Fly (`Shift`: faster) |
| Double-click in the 3D view | Turn around this point |
| `F2` / `Del` | Rename / Delete |
| `F11` | 3D view in the whole window |

</details>

## Build from source

You need Windows, Node.js 22 or newer, Visual Studio Build Tools with the C++ workload, CMake 3.24 or newer, and Git.

```powershell
npm install
npm run build        # C++ engine, then the app
npm start

npm test             # rules check, C++ tests and TypeScript tests
npm run smoke        # starts the real app and checks it
npm run package:win  # installer and portable .exe, in release/
```

| Folder | Contents |
| :----- | :------- |
| `native/` | C++20 engine: file formats, octree, algorithms, SIMD kernels, tests |
| `src/engine/` | 3D view: WebGPU compute rasterizer and WebGL 2 fallback |
| `src/ui/` | React user interface |
| `src/main/`, `src/native-host/`, `src/preload/` | Electron: windows, files, and the process the C++ engine runs in |

## License

[MIT](./LICENSE) © Iustin Margarit. The licenses of the open-source components are in [THIRD_PARTY_LICENSES.txt](./THIRD_PARTY_LICENSES.txt).
