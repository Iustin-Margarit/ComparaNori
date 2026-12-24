/**
 * 12.1c (BL-134): clouds in feet were shown and measured as "m". The unit comes from the file's own
 * coordinate system; coordinates and results are never converted.
 */
import { readdirSync, readFileSync } from 'node:fs';
import { beforeEach, describe, expect, it } from 'vitest';
import type { CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';
import { compileRequest } from '@shared/assistant/compile';
import { modelRequest } from '@shared/assistant/model';
import { commonUnit, currentUnit, setCurrentUnit, shortLength, unitFromEpsgCode, unitFromWkt } from '@shared/units';
import { formatScaleLength } from '@engine/camera/scaleBar';
import { useSceneStore } from '@ui/stores/sceneStore';

// What autzen-classified.laz holds (EPSG:2992 + EPSG:6360): degrees, feet and US survey feet.
const AUTZEN =
  'COMPD_CS["NAD83 / Oregon GIC Lambert (ft) + NAVD88 height (ftUS)",PROJCS["NAD83 / Oregon GIC Lambert (ft)",GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["false_easting",1312335.958],UNIT["foot",0.3048,AUTHORITY["EPSG","9002"]],AXIS["Easting",EAST]],VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],UNIT["US survey foot",0.304800609601219]]]';
const UTM = 'PROJCS["WGS 84 / UTM zone 34N",GEOGCS["WGS 84",UNIT["degree",0.0174532925199433]],PARAMETER["false_easting",500000],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]';
const WKT2_FT_US =
  'PROJCRS["NAD83 / Ohio North (ftUS)",BASEGEOGCRS["NAD83",ANGLEUNIT["degree",0.0174532925199433]],CONVERSION["x",PARAMETER["False easting",1968500,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["easting (X)",east,ORDER[1],LENGTHUNIT["US survey foot",0.304800609601219]],AXIS["northing (Y)",north,ORDER[2],LENGTHUNIT["US survey foot",0.304800609601219]]]';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
const scene = () => useSceneStore.getState();
let next = 1;
const addCloud = (crsWkt: string, linearUnitCode = 0): string =>
  scene().addPointCloudEntity({
    name: `c${next}`,
    cloudId: next,
    octreeMeta: { octreeId: next, name: 'c', localBounds: bounds, scalarMin: 0, scalarMax: 1, globalShift: [0, 0, 0], nodes: [] } as unknown as OctreeMeta,
    cloudSummary: { id: next++, name: 'c', crsWkt, linearUnitCode, version: 1, globalShift: [0, 0, 0], localBounds: bounds, scalarFieldNames: [] } as unknown as CloudSummary,
  });

beforeEach(() => scene().resetStore());

describe('12.1c: the unit a file names', () => {
  it('is read from the map part of WKT 1 and 2, not from degrees, parameters or heights', () => {
    expect(unitFromWkt(AUTZEN)).toBe('ft');
    expect(unitFromWkt(UTM)).toBe('m');
    expect(unitFromWkt(WKT2_FT_US)).toBe('ft');
    expect(unitFromWkt('GEOGCS["WGS84",UNIT["Degree",0.0174]]')).toBeNull();
    expect(unitFromWkt('PROJCS["x",UNIT["yard",0.9144]]')).toBe('units');
    for (const odd of ['', 'PROJCS[[[', 'PROJCS["a]b",UNIT["f""t",0.3048]]]]]', undefined]) expect(() => unitFromWkt(odd)).not.toThrow();
    expect([0, 9001, 9002, 9003, 9036].map(unitFromEpsgCode)).toEqual([null, 'm', 'ft', 'ft', 'units']);
  });

  it('is "units" when clouds in feet and metres are open together', () => {
    expect(commonUnit([null, 'ft', 'ft'], 'm')).toBe('ft');
    expect(commonUnit(['m', null, 'ft'], 'm')).toBe('units');
    expect(commonUnit([null], 'ft')).toBe('ft');
  });
});

describe('12.1c: the scene shows it', () => {
  it('follows what is open, and stays for a mesh made from a cloud in feet', () => {
    expect(currentUnit()).toBe('m');
    const ft = addCloud(AUTZEN);
    expect(scene().lengthUnit).toBe('ft');
    scene().addMeshEntity({ name: 'mesh', meshSummary: { id: 1, localBounds: bounds, globalBounds: bounds } as unknown as MeshSummary });
    scene().removeEntities([ft]);
    expect(currentUnit()).toBe('ft');
    addCloud(UTM);
    expect(scene().lengthUnit).toBe('m');
    addCloud('', 9003);
    expect(scene().lengthUnit).toBe('units');
    scene().resetStore();
    expect([scene().lengthUnit, currentUnit()]).toEqual(['m', 'm']);
  });

  it('names lengths: metres get cm and mm, feet get decimals', () => {
    expect([1500, 2.5, 0.042, 0.003].map((v) => shortLength(v))).toEqual(['1.5 km', '2.5 m', '4.2 cm', '3 mm']);
    setCurrentUnit('ft');
    expect([1500, 2.5, 0.042].map((v) => shortLength(v))).toEqual(['1500 ft', '2.5 ft', '0.042 ft']);
    expect([formatScaleLength(500), formatScaleLength(0.2), formatScaleLength(0)]).toEqual(['500 ft', '0.2 ft', '0 ft']);
    setCurrentUnit('m');
  });

  it('typed lengths with a unit are converted to the scene, bare numbers are not', () => {
    const distance = (text: string): unknown => compileRequest(text, { clouds: [{ id: 'a', name: 'a' }], meshes: [] }).steps[0]?.params.minDistance;
    expect([distance('subsample to 5 cm'), distance('subsample to 1 ft')]).toEqual([0.05, 0.3048]);
    setCurrentUnit('ft');
    expect([distance('subsample to 1 ft'), distance('subsample to 0.5 m')]).toEqual([1, 1.64042]);
    const { messages } = modelRequest('clean', { clouds: [{ id: 'a', name: 'a' }], meshes: [] }, { a: { pointCount: 5, size: [10, 20, 30] } as never });
    expect(messages[0].content).toContain('All lengths are in feet');
    expect(messages[1].content).toContain('10 ft x 20 ft x 30 ft');
    setCurrentUnit('m');
  });

  it('no panel writes a fixed "m" after a number', () => {
    // 12.3: the height range of a raster and the start of a profile still did.
    const fixed = /(?:\}|\]|>\d+) ?(?:m|mm|cm|m²|m³)(?=[<·,)]| [·|(])/;
    for (const f of readdirSync('src/ui/components', { recursive: true, encoding: 'utf8' }).filter((n) => n.endsWith('.tsx'))) {
      const lines = readFileSync(`src/ui/components/${f}`, 'utf8').split(/\r?\n/);
      expect(lines.filter((l) => fixed.test(l) && !/^\s*(\*|\/\/)/.test(l) && !l.includes("=== 'm'")), f).toEqual([]);
    }
  });
});
