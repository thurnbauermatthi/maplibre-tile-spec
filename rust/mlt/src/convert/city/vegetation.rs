//! 3D vegetation meshes (`SolitaryVegetationObject` and `PlantCover`), either kept as solid surfaces or fitted to `ImplicitGeometry` leaf-card clouds.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use anyhow::Result as AnyResult;
use rustc_hash::FxHashMap;
use union_find::{QuickUnionUf, UnionBySize, UnionFind as _};

use super::crs::Reprojector;
use super::model::{Lod, Lods, OwnedPolygon, Part, SourcePolygon, Surface};
use super::triangulate::Triangulator;

/// Minimum disconnected 2-triangle / 4-vertex billboard cards for a prototype to be treated as an alpha-textured leaf-card cloud.
const MIN_LEAF_CARD_QUADS: usize = 6;
/// Sides of the tapered trunk prism at the highest zoom.
const TRUNK_SIDES: usize = 5;
/// Sides per ring of the staggered geodesic crown at the highest zoom (`36` triangles).
const CROWN_HIGH_SIDES: usize = 6;
/// Sides per ring of the staggered geodesic crown at lower zooms (`16` triangles).
const CROWN_LOW_SIDES: usize = 4;

/// A compiled local-space vegetation prototype ready to be placed, scaled and reprojected per instance.
pub struct PreparedTemplate {
    surfaces: Vec<LocalSurface>,
    /// Local z of the ground reference point (`0.0` for `ImplicitGeometry` prototypes).
    ground_z: f64,
    pub pre_simplified: bool,
}

struct LocalSurface {
    part: Part,
    lods: Lods,
    positions: Vec<[f64; 3]>,
    triangles: Arc<[[u32; 3]]>,
    mirrored_triangles: Arc<[[u32; 3]]>,
}

impl LocalSurface {
    fn new(part: Part, lods: Lods, positions: Vec<[f64; 3]>, triangles: Vec<[u32; 3]>) -> Self {
        let mirrored: Vec<[u32; 3]> = triangles.iter().map(|&[a, b, c]| [a, c, b]).collect();
        Self {
            part,
            lods,
            positions,
            triangles: triangles.into(),
            mirrored_triangles: mirrored.into(),
        }
    }
}

/// Applies the 4x4 row-major `matrix` and `reference_point` of a `CityGML` or `CityJSON` `ImplicitGeometry` to `point`.
#[must_use]
pub fn transform_point(
    matrix: &[f64; 16],
    reference_point: [f64; 3],
    [x, y, z]: [f64; 3],
) -> [f64; 3] {
    [
        matrix[0].mul_add(x, matrix[1].mul_add(y, matrix[2].mul_add(z, matrix[3])))
            + reference_point[0],
        matrix[4].mul_add(x, matrix[5].mul_add(y, matrix[6].mul_add(z, matrix[7])))
            + reference_point[1],
        matrix[8].mul_add(x, matrix[9].mul_add(y, matrix[10].mul_add(z, matrix[11])))
            + reference_point[2],
    ]
}

/// Determinant of the upper-left 3x3 linear part of a 4x4 row-major transformation matrix; negative when it mirrors winding.
#[must_use]
pub fn det3x3(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8])
}

/// Compiles the local-space `polygons` of a vegetation template once so thousands of instances only transform and reproject its vertices.
pub fn prepare_template(
    polygons: &[SourcePolygon],
    triangulator: &mut Triangulator,
) -> Option<PreparedTemplate> {
    let triangulated = triangulate_local(polygons, false, triangulator);
    if triangulated.is_empty() {
        return None;
    }
    if let Some(leaf_card_tree) = synthesize_from_leaf_cards(&triangulated) {
        return Some(leaf_card_tree);
    }
    Some(classify_solid_vegetation(triangulated))
}

/// Places `prepared` with `matrix` and `reference_point` and reprojects its surfaces into geodetic coordinates.
pub fn instantiate_template(
    prepared: &PreparedTemplate,
    matrix: &[f64; 16],
    reference_point: [f64; 3],
    reprojector: &Reprojector,
) -> AnyResult<(Vec<Surface>, f64)> {
    let mirrored = det3x3(matrix) < 0.0;
    let mut surfaces = Vec::with_capacity(prepared.surfaces.len());
    for local in &prepared.surfaces {
        let mut positions: Vec<[f64; 3]> = local
            .positions
            .iter()
            .map(|&p| transform_point(matrix, reference_point, p))
            .collect();
        reprojector.to_geodetic(&mut positions)?;
        let triangles = if mirrored {
            Arc::clone(&local.mirrored_triangles)
        } else {
            Arc::clone(&local.triangles)
        };
        surfaces.push(Surface {
            part: local.part,
            lods: local.lods,
            positions,
            triangles,
        });
    }
    let mut ground_pt = [transform_point(
        matrix,
        reference_point,
        [0.0, 0.0, prepared.ground_z],
    )];
    reprojector.to_geodetic(&mut ground_pt)?;
    Ok((surfaces, ground_pt[0][2]))
}

/// Builds geodetic `Trunk` and `Crown` surfaces from explicit `polygons` of a vegetation object.
pub fn explicit_surfaces(
    polygons: Vec<OwnedPolygon>,
    pinned: Option<Lod>,
    reprojector: &Reprojector,
    triangulator: &mut Triangulator,
) -> AnyResult<Option<(Vec<Surface>, f64, bool)>> {
    let mut best_lod: Option<Lod> = None;
    for p in &polygons {
        if pinned.is_none_or(|want| p.lod == want) {
            best_lod = Some(best_lod.map_or(p.lod, |cur| cur.max(p.lod)));
        }
    }
    let Some(target_lod) = best_lod else {
        return Ok(None);
    };
    let chosen: Vec<SourcePolygon> = polygons
        .into_iter()
        .filter(|p| p.lod == target_lod)
        .map(|p| p.polygon)
        .collect();
    let triangulated = triangulate_local(&chosen, reprojector.geographic, triangulator);
    if triangulated.is_empty() {
        return Ok(None);
    }
    let prepared = if !reprojector.geographic
        && let Some(tree) = synthesize_from_leaf_cards(&triangulated)
    {
        tree
    } else {
        classify_solid_vegetation(triangulated)
    };
    let mut surfaces = Vec::with_capacity(prepared.surfaces.len());
    for local in prepared.surfaces {
        let mut positions = local.positions;
        reprojector.to_geodetic(&mut positions)?;
        surfaces.push(Surface {
            part: local.part,
            lods: local.lods,
            positions,
            triangles: local.triangles,
        });
    }
    let first_xy = surfaces
        .first()
        .and_then(|s| s.positions.first())
        .copied()
        .unwrap_or([0.0; 3]);
    let ground = if reprojector.geographic {
        prepared.ground_z
    } else {
        let mut gp = [[0.0, 0.0, prepared.ground_z]];
        // Only z scaling depends on `z_to_metres`; borrow a valid horizontal point near the object so proj4rs succeeds.
        if let Some(p0) = chosen.first().and_then(|p| p.points.first()).copied() {
            gp[0] = [p0[0], p0[1], prepared.ground_z];
            reprojector.to_geodetic(&mut gp)?;
            gp[0][2]
        } else {
            first_xy[2]
        }
    };
    Ok(Some((surfaces, ground, prepared.pre_simplified)))
}

struct TriangulatedPolygon {
    part: Option<Part>,
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
}

fn triangulate_local(
    polygons: &[SourcePolygon],
    geographic: bool,
    triangulator: &mut Triangulator,
) -> Vec<TriangulatedPolygon> {
    let mut out = Vec::with_capacity(polygons.len());
    for polygon in polygons {
        let mut triangles = Vec::new();
        if triangulator
            .polygon(&polygon.points, &polygon.ends, geographic, &mut triangles)
            .is_some()
        {
            out.push(TriangulatedPolygon {
                part: polygon.part,
                positions: polygon.points.clone(),
                triangles,
            });
        }
    }
    out
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "millimetre-quantised local coordinates of a tree or building fit an i64"
)]
fn quant_key([x, y, z]: [f64; 3]) -> [i64; 3] {
    [
        (x * 10_000.0).round() as i64,
        (y * 10_000.0).round() as i64,
        (z * 10_000.0).round() as i64,
    ]
}

struct ComponentStats {
    vertices: Vec<[f64; 3]>,
    tri_count: usize,
    min_z: f64,
    max_z: f64,
    max_r: f64,
    span_xy: f64,
}

fn connected_components(polys: &[TriangulatedPolygon]) -> (Vec<ComponentStats>, Vec<usize>) {
    let mut vertex_ids: FxHashMap<[i64; 3], usize> = FxHashMap::default();
    let mut unique_pts: Vec<[f64; 3]> = Vec::new();
    let mut poly_first_vid: Vec<usize> = Vec::with_capacity(polys.len());
    let mut tri_vids: Vec<[usize; 3]> = Vec::new();

    for poly in polys {
        let mut local_map = Vec::with_capacity(poly.positions.len());
        for &p in &poly.positions {
            let next = unique_pts.len();
            let id = *vertex_ids.entry(quant_key(p)).or_insert_with(|| {
                unique_pts.push(p);
                next
            });
            local_map.push(id);
        }
        poly_first_vid.push(local_map.first().copied().unwrap_or(0));
        for &[a, b, c] in &poly.triangles {
            tri_vids.push([
                local_map[a as usize],
                local_map[b as usize],
                local_map[c as usize],
            ]);
        }
    }

    let mut uf = QuickUnionUf::<UnionBySize>::new(unique_pts.len());
    for &[a, b, c] in &tri_vids {
        uf.union(a, b);
        uf.union(b, c);
    }

    let mut root_to_comp: FxHashMap<usize, usize> = FxHashMap::default();
    let mut comps: Vec<ComponentStats> = Vec::new();
    for (vid, &pt) in unique_pts.iter().enumerate() {
        let root = uf.find(vid);
        let cid = *root_to_comp.entry(root).or_insert_with(|| {
            let idx = comps.len();
            comps.push(ComponentStats {
                vertices: Vec::new(),
                tri_count: 0,
                min_z: f64::INFINITY,
                max_z: f64::NEG_INFINITY,
                max_r: 0.0,
                span_xy: 0.0,
            });
            idx
        });
        let comp = &mut comps[cid];
        comp.vertices.push(pt);
        comp.min_z = comp.min_z.min(pt[2]);
        comp.max_z = comp.max_z.max(pt[2]);
        comp.max_r = comp.max_r.max(pt[0].hypot(pt[1]));
    }
    for &[a, _, _] in &tri_vids {
        let cid = root_to_comp[&uf.find(a)];
        comps[cid].tri_count += 1;
    }
    for comp in &mut comps {
        let (mut x0, mut x1, mut y0, mut y1) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for &[x, y, _] in &comp.vertices {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        comp.span_xy = (x1 - x0).max(y1 - y0);
    }
    let poly_comp = poly_first_vid
        .into_iter()
        .map(|vid| root_to_comp[&uf.find(vid)])
        .collect();
    (comps, poly_comp)
}

/// Detects an alpha-textured billboard leaf-card cloud (such as Hamburg's `FME_GeometryIntance*` prototypes)
/// and fits a watertight `Crown` + tapered `Trunk` mesh to its 3D envelope.
fn synthesize_from_leaf_cards(polys: &[TriangulatedPolygon]) -> Option<PreparedTemplate> {
    if polys.iter().any(|p| p.part.is_some()) {
        return None;
    }
    let (comps, _) = connected_components(polys);
    let is_quad = |c: &ComponentStats| c.vertices.len() <= 4 && c.tri_count <= 2;
    let quad_count = comps.iter().filter(|c| is_quad(c)).count();
    if quad_count < MIN_LEAF_CARD_QUADS {
        return None;
    }

    let max_z_all = comps
        .iter()
        .map(|c| c.max_z)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_r_quads = comps
        .iter()
        .filter(|c| is_quad(c))
        .map(|c| c.max_r)
        .fold(0.0_f64, f64::max);
    if max_z_all <= 0.1 || max_r_quads <= 0.05 {
        return None;
    }

    // Ignore tiny root-flare grass-tuft cards placed right at z ~ 0.
    let mut canopy_pts: Vec<[f64; 3]> = comps
        .iter()
        .filter(|c| is_quad(c) && !(c.max_z < 0.20 * max_z_all && c.max_r < 0.35 * max_r_quads))
        .flat_map(|c| c.vertices.iter().copied())
        .collect();
    if canopy_pts.len() < 8 {
        canopy_pts = comps
            .iter()
            .filter(|c| is_quad(c))
            .flat_map(|c| c.vertices.iter().copied())
            .collect();
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "a prototype holds at most a few thousand vertices"
    )]
    let inv_n = 1.0 / (canopy_pts.len() as f64);
    let cx = canopy_pts.iter().map(|p| p[0]).sum::<f64>() * inv_n;
    let cy = canopy_pts.iter().map(|p| p[1]).sum::<f64>() * inv_n;

    let mut zs: Vec<f64> = canopy_pts.iter().map(|p| p[2]).collect();
    zs.sort_unstable_by(f64::total_cmp);
    let crown_z1 = *zs.last()?;
    let crown_z0 = quantile(&zs, 0.05).clamp(0.12 * crown_z1, 0.70 * crown_z1);
    let crown_h = (crown_z1 - crown_z0).max(0.2);

    // Measure trunk base from the non-quad component touching near z = 0.
    let trunk_pts: Vec<[f64; 3]> = comps
        .iter()
        .filter(|c| !is_quad(c) && c.min_z < 0.15 * crown_z1)
        .flat_map(|c| c.vertices.iter().copied())
        .filter(|p| p[2] <= 0.15 * crown_z1)
        .collect();
    let (tx0, ty0, r_trunk) = if trunk_pts.is_empty() {
        (0.0, 0.0, (0.06 * max_r_quads).clamp(0.08, 0.60))
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "trunk base has a few dozen vertices"
        )]
        let inv = 1.0 / (trunk_pts.len() as f64);
        let mx = trunk_pts.iter().map(|p| p[0]).sum::<f64>() * inv;
        let my = trunk_pts.iter().map(|p| p[1]).sum::<f64>() * inv;
        let mr = trunk_pts
            .iter()
            .map(|p| (p[0] - mx).hypot(p[1] - my))
            .sum::<f64>()
            * inv;
        (mx, my, mr.clamp(0.08, 0.80))
    };

    let z_trunk_top = crown_h.mul_add(0.30, crown_z0).min(0.75 * crown_z1);
    let trunk_high = build_trunk(
        [tx0, ty0, 0.0],
        [
            tx0.mul_add(0.4, cx * 0.6),
            ty0.mul_add(0.4, cy * 0.6),
            z_trunk_top,
        ],
        r_trunk,
        r_trunk * 0.65,
    );
    let crown_high = build_geodesic_crown(
        &canopy_pts,
        [cx, cy],
        crown_z0,
        crown_z1,
        &[(0.24, 0.0, 0.42), (0.55, 0.30, 0.76), (0.82, 0.64, 1.0)],
        CROWN_HIGH_SIDES,
        Lods::Highest,
    );
    let crown_low = build_geodesic_crown(
        &canopy_pts,
        [cx, cy],
        crown_z0,
        crown_z1,
        &[(0.34, 0.0, 0.58), (0.74, 0.46, 1.0)],
        CROWN_LOW_SIDES,
        Lods::Lod2,
    );

    Some(PreparedTemplate {
        surfaces: vec![trunk_high, crown_high, crown_low],
        ground_z: 0.0,
        pre_simplified: true,
    })
}

fn build_trunk(base: [f64; 3], top: [f64; 3], r_base: f64, r_top: f64) -> LocalSurface {
    let mut positions = Vec::with_capacity(TRUNK_SIDES * 2);
    for k in 0..TRUNK_SIDES {
        #[expect(clippy::cast_precision_loss, reason = "TRUNK_SIDES is small")]
        let angle = TAU * (k as f64) / (TRUNK_SIDES as f64);
        let (s, c) = angle.sin_cos();
        positions.push([
            r_base.mul_add(c, base[0]),
            r_base.mul_add(s, base[1]),
            base[2],
        ]);
    }
    for k in 0..TRUNK_SIDES {
        #[expect(clippy::cast_precision_loss, reason = "TRUNK_SIDES is small")]
        let angle = TAU * (k as f64) / (TRUNK_SIDES as f64);
        let (s, c) = angle.sin_cos();
        positions.push([r_top.mul_add(c, top[0]), r_top.mul_add(s, top[1]), top[2]]);
    }
    let mut triangles = Vec::with_capacity(TRUNK_SIDES * 4 - 4);
    #[expect(clippy::cast_possible_truncation, reason = "TRUNK_SIDES fits u32")]
    let n = TRUNK_SIDES as u32;
    for i in 1..(n - 1) {
        triangles.push([0, i + 1, i]);
    }
    for k in 0..n {
        let next = (k + 1) % n;
        triangles.push([k, next, n + next]);
        triangles.push([k, n + next, n + k]);
    }
    for i in 1..(n - 1) {
        triangles.push([n, n + i, n + i + 1]);
    }
    LocalSurface::new(Part::Trunk, Lods::Highest, positions, triangles)
}

fn build_geodesic_crown(
    canopy_pts: &[[f64; 3]],
    [cx, cy]: [f64; 2],
    z0: f64,
    z1: f64,
    bands: &[(f64, f64, f64)],
    sides: usize,
    lods: Lods,
) -> LocalSurface {
    let h = (z1 - z0).max(0.2);
    let mut all_rs: Vec<f64> = canopy_pts
        .iter()
        .map(|p| (p[0] - cx).hypot(p[1] - cy))
        .collect();
    all_rs.sort_unstable_by(f64::total_cmp);
    let fallback_r = quantile(&all_rs, 0.85).max(0.25);

    let mut positions = Vec::with_capacity(2 + bands.len() * sides);
    positions.push([cx, cy, z0]);

    #[expect(clippy::cast_precision_loss, reason = "sides is 4 or 6")]
    let sides_f64 = sides as f64;
    let sector_step = TAU / sides_f64;
    let half_sector = PI / sides_f64.max(1.0);

    for (b, &(t_ring, t_lo, t_hi)) in bands.iter().enumerate() {
        let z_lo = h.mul_add(t_lo, z0);
        let z_hi = h.mul_add(t_hi, z0);
        let z_ring = h.mul_add(t_ring, z0);
        let band_pts: Vec<(f64, f64)> = canopy_pts
            .iter()
            .filter(|p| p[2] >= z_lo && p[2] <= z_hi)
            .map(|p| {
                let dx = p[0] - cx;
                let dy = p[1] - cy;
                (dy.atan2(dx), dx.hypot(dy))
            })
            .collect();
        let mut band_rs: Vec<f64> = band_pts.iter().map(|&(_, r)| r).collect();
        band_rs.sort_unstable_by(f64::total_cmp);
        let r_band = if band_rs.is_empty() {
            fallback_r * 0.8
        } else {
            quantile(&band_rs, 0.90).max(0.20)
        };

        let phase = if b % 2 == 1 { half_sector } else { 0.0 };
        for k in 0..sides {
            #[expect(clippy::cast_precision_loss, reason = "sides is 4 or 6")]
            let phi = sector_step.mul_add(k as f64, phase);
            let mut sec_rs: Vec<f64> = band_pts
                .iter()
                .filter(|&&(ang, _)| angle_diff(ang, phi) <= sector_step * 0.85)
                .map(|&(_, r)| r)
                .collect();
            let r = if sec_rs.len() >= 3 {
                sec_rs.sort_unstable_by(f64::total_cmp);
                quantile(&sec_rs, 0.90).mul_add(0.65, r_band * 0.35)
            } else {
                r_band
            };
            let (s, c) = phi.sin_cos();
            positions.push([r.mul_add(c, cx), r.mul_add(s, cy), z_ring]);
        }
    }

    let top_idx = positions.len();
    positions.push([cx, cy, z1]);

    #[expect(clippy::cast_possible_truncation, reason = "crown vertex count < 64")]
    let n = sides as u32;
    let mut triangles = Vec::with_capacity(sides * (2 * bands.len()));

    // Bottom cap: apex 0 to ring 0 (1..=n), wound outward (downward).
    for k in 0..n {
        let next = (k + 1) % n;
        triangles.push([0, 1 + next, 1 + k]);
    }
    // Antiprism bands between ring b and ring b + 1.
    for b in 0..bands.len().saturating_sub(1) {
        #[expect(clippy::cast_possible_truncation, reason = "band count < 8")]
        let lo = 1 + (b as u32) * n;
        let hi = lo + n;
        if b % 2 == 0 {
            // Even -> odd: hi[k] sits at angle lo[k] + half_sector.
            for k in 0..n {
                let next = (k + 1) % n;
                triangles.push([lo + k, lo + next, hi + k]);
                triangles.push([lo + next, hi + next, hi + k]);
            }
        } else {
            // Odd -> even: lo[k] sits at angle hi[k] + half_sector (between hi[k] and hi[next]).
            for k in 0..n {
                let next = (k + 1) % n;
                triangles.push([lo + k, hi + next, hi + k]);
                triangles.push([lo + k, lo + next, hi + next]);
            }
        }
    }
    // Top cap: last ring to top_idx, wound outward (upward).
    #[expect(clippy::cast_possible_truncation, reason = "crown vertex count < 64")]
    let last_ring = 1 + ((bands.len() - 1) as u32) * n;
    #[expect(clippy::cast_possible_truncation, reason = "crown vertex count < 64")]
    let top_u32 = top_idx as u32;
    for k in 0..n {
        let next = (k + 1) % n;
        triangles.push([last_ring + k, last_ring + next, top_u32]);
    }

    LocalSurface::new(Part::Crown, lods, positions, triangles)
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(TAU);
    d.min(TAU - d)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "quantile index clamped to 0..sorted.len()"
)]
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Classifies explicit solid vegetation surfaces into `Trunk` (`Lods::Highest` when a wider `Crown` sits above) and `Crown` (`Lods::Both`).
fn classify_solid_vegetation(polys: Vec<TriangulatedPolygon>) -> PreparedTemplate {
    let (comps, poly_comp) = connected_components(&polys);
    let min_z = comps.iter().map(|c| c.min_z).fold(f64::INFINITY, f64::min);
    let max_z = comps
        .iter()
        .map(|c| c.max_z)
        .fold(f64::NEG_INFINITY, f64::max);
    let height = (max_z - min_z).max(0.0);
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for c in &comps {
        for &[x, y, _] in &c.vertices {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    let total_span = (x1 - x0).max(y1 - y0);

    let is_trunk_comp: Vec<bool> = comps
        .iter()
        .map(|c| {
            comps.len() > 1
                && total_span > 0.0
                && c.min_z <= height.mul_add(0.15, min_z)
                && c.span_xy <= 0.55 * total_span
        })
        .collect();
    let has_crown_comp = is_trunk_comp.iter().any(|&t| !t);

    let mut surfaces = Vec::with_capacity(polys.len());
    for (poly, cid) in polys.into_iter().zip(poly_comp) {
        let part = poly
            .part
            .unwrap_or(if is_trunk_comp[cid] && has_crown_comp {
                Part::Trunk
            } else {
                Part::Crown
            });
        let lods = if part == Part::Trunk && has_crown_comp {
            Lods::Highest
        } else {
            Lods::Both
        };
        surfaces.push(LocalSurface::new(
            part,
            lods,
            poly.positions,
            poly.triangles,
        ));
    }
    PreparedTemplate {
        surfaces,
        ground_z: if min_z.is_finite() { min_z } else { 0.0 },
        pre_simplified: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::city::orient::{is_closed_shell, signed_volume_x6};

    #[test]
    fn leaf_card_prototype_synthesizes_closed_outward_crown_and_trunk() {
        // Build a synthetic trunk prism + 12 leaf-card quads around a 10 m crown.
        let mut polygons = Vec::new();
        // Trunk quad walls at z = 0..4
        for (a, b) in [
            ([-0.2, -0.2], [0.2, -0.2]),
            ([0.2, -0.2], [0.2, 0.2]),
            ([0.2, 0.2], [-0.2, 0.2]),
            ([-0.2, 0.2], [-0.2, -0.2]),
        ] {
            polygons.push(SourcePolygon {
                part: None,
                lods: Lods::Both,
                points: vec![
                    [a[0], a[1], 0.0],
                    [b[0], b[1], 0.0],
                    [b[0], b[1], 4.0],
                    [a[0], a[1], 4.0],
                ],
                ends: vec![4],
            });
        }
        for k in 0..12 {
            let ang = TAU * f64::from(k) / 12.0;
            let (s, c) = ang.sin_cos();
            let z_lo = 2.5 + 0.4 * f64::from(k % 3);
            let z_hi = z_lo + 6.0;
            let r = 3.5;
            let p0 = [r * c - 0.5 * s, r * s + 0.5 * c, z_lo];
            let p1 = [r * c + 0.5 * s, r * s - 0.5 * c, z_lo];
            let p2 = [0.6 * r * c + 0.5 * s, 0.6 * r * s - 0.5 * c, z_hi];
            let p3 = [0.6 * r * c - 0.5 * s, 0.6 * r * s + 0.5 * c, z_hi];
            polygons.push(SourcePolygon {
                part: None,
                lods: Lods::Both,
                points: vec![p0, p1, p2],
                ends: vec![3],
            });
            polygons.push(SourcePolygon {
                part: None,
                lods: Lods::Both,
                points: vec![p0, p2, p3],
                ends: vec![3],
            });
        }

        let mut triangulator = Triangulator::default();
        let prepared = prepare_template(&polygons, &mut triangulator).unwrap();
        assert!(prepared.pre_simplified);
        assert_eq!(prepared.surfaces.len(), 3);
        assert_eq!(prepared.surfaces[0].part, Part::Trunk);
        assert_eq!(prepared.surfaces[0].lods, Lods::Highest);

        for surf in &prepared.surfaces {
            assert!(is_closed_shell(&surf.triangles));
            // Convert local (east, north, up) to grid (east, south = -north, up) for signed_volume_x6.
            #[expect(clippy::cast_possible_truncation, reason = "test coordinates in mm")]
            let grid: Vec<[i32; 3]> = surf
                .positions
                .iter()
                .map(|&[x, y, z]| {
                    [
                        (x * 1000.0).round() as i32,
                        (-y * 1000.0).round() as i32,
                        (z * 1000.0).round() as i32,
                    ]
                })
                .collect();
            assert!(signed_volume_x6(&grid, &surf.triangles) > 0);
        }
    }
}
