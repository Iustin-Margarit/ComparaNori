import { describe, it, expect } from 'vitest';
// @ts-expect-error -- plain ESM script without type declarations
import { shareableFunctions } from '../scripts/check-isa-objects.mjs';

// H-25: scripts/check-isa-objects.mjs flags functions an ISA object defines that the linker may
// substitute for baseline callers. Fixture lines are real `dumpbin /symbols` output (MSVC 14.52)
// from probe_avx2.cpp.obj before the H-25 fix, trimmed.
const BEFORE = `
006 00000000 SECT3  notype       Static       | .text$mn
    Section length  214, #relocs    3, #linenums    0, checksum E1292F35, selection    1 (pick no duplicates)
008 00000000 SECT4  notype       Static       | .text$mn
    Section length   1C, #relocs    0, #linenums    0, checksum FBE1518C, selection    2 (pick any)
00A 00000000 SECT6  notype       Static       | .text$mn
    Section length    9, #relocs    1, #linenums    0, checksum A985D0F2, selection    2 (pick any)
00C 00000000 SECT8  notype       Static       | .xdata
    Section length    8, #relocs    0, #linenums    0, checksum EEF02251, selection    5 (pick associative Section 0x3)
010 00000000 SECT3  notype ()    External     | ?compute_minmax_f32_avx2@cnori@@YA?AUMinMaxResult@1@PEBM_K@Z (struct cnori::MinMaxResult __cdecl cnori::compute_minmax_f32_avx2(float const *,unsigned __int64))
013 00000000 SECT4  notype ()    Static       | ?hmin256_ps@?A0xa4d14cb4@cnori@@YAMT__m256@@@Z (float __cdecl cnori::\`anonymous namespace'::hmin256_ps(union __m256))
017 00000000 SECT6  notype ()    External     | ?infinity@?$numeric_limits@M@std@@SAMXZ (public: static float __cdecl std::numeric_limits<float>::infinity(void))
01B 00000000 UNDEF  notype ()    External     | _fdclass
01C 00000000 SECT8  notype       Static       | $unwind$?compute_minmax_f32_avx2@cnori@@YA?AUMinMaxResult@1@PEBM_K@Z
`;

describe('H-25 ISA object check (check-isa-objects.mjs)', () => {
  it('flags an external pick-any function (std::numeric_limits<float>::infinity) and nothing else', () => {
    const hits = shareableFunctions(BEFORE) as Array<{ section: string; symbol: string; selection: string }>;
    expect(hits).toHaveLength(1);
    expect(hits[0].section).toBe('SECT6');
    expect(hits[0].selection).toBe('2 (pick any)');
    expect(hits[0].symbol).toMatch(/numeric_limits@M@std/);
  });

  it('accepts our unique entry points, static helpers and undefined references', () => {
    const after = BEFORE.split('\n').filter((l) => !l.includes('numeric_limits')).join('\n');
    expect(shareableFunctions(after)).toEqual([]);
  });

  it('flags every substitutable selection (same size, exact match, largest), not only pick any', () => {
    for (const sel of ['3 (pick same size)', '4 (pick exact match)', '6 (pick largest)']) {
      const text = BEFORE.replace('selection    2 (pick any)\n00C', `selection    ${sel}\n00C`);
      const hits = shareableFunctions(text) as Array<{ selection: string }>;
      expect(hits.map((h) => h.selection)).toEqual([sel]);
    }
  });
});
