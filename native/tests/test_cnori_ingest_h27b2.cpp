// H-27b2: streaming ingest into `.cnori` v2.
//
// The contract: ingesting a scan gives exactly the file `load -> build_morton_octree -> save_cnori`
// writes for it, byte for byte, whatever the bucket size (forced small here so the octree above
// level L is replayed, buckets split ancestors, leaf ancestors absorb cells and single cells exceed
// the capacity), the batch size or the octree options. On a mismatch the node tables are compared
// first, so a failure names the first node that differs.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cnori_ingest.hpp"
#include "cnori/cnori_store.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::string kLas = CNORI_LAZPERF_TESTDATA;

std::string data_file(const std::string& dir, const std::string& rel) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / dir / rel).string();
}

struct TempDir {
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-h27b2-" + std::to_string(rd()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
  std::vector<std::string> entries() const {
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(path)) out.push_back(cnori::path_to_utf8(e.path().filename()));
    std::sort(out.begin(), out.end());
    return out;
  }
  fs::path path;
};

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(cnori::utf8_path(p), std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// `load -> build_morton_octree(opts) -> save_cnori` of scan `scan`.
void write_reference(const std::string& in, size_t scan, const cnori::OctreeBuildOptions& opts, const std::string& out,
                     const cnori::LoadOptions& lo = {}) {
  const auto loaded = cnori::load_point_cloud(in, lo);
  REQUIRE(loaded.ok);
  REQUIRE(scan < loaded.clouds.size());
  const cnori::PointCloud& c = loaded.clouds[scan];
  const auto built = cnori::build_morton_octree(c, opts);
  REQUIRE(built.ok);
  std::string err;
  const bool saved = cnori::save_cnori(c, built.octree.get(), out, &err);
  INFO(err);
  REQUIRE(saved);
}

/// Both files are byte-identical; on a difference, the first differing node is reported.
void require_same_file(const std::string& got_path, const std::string& want_path) {
  const auto got = read_all(got_path);
  const auto want = read_all(want_path);
  if (got == want) return;
  const auto a = cnori::open_cnori(got_path);
  const auto b = cnori::open_cnori(want_path);
  INFO("ingest opens: " << a.ok << " " << a.error);
  REQUIRE(b.ok);
  if (a.ok) {
    INFO("nodes " << a.octree->nodes.size() << " vs " << b.octree->nodes.size() << ", depth " << a.octree->max_depth
                  << " vs " << b.octree->max_depth);
    REQUIRE(a.octree->nodes.size() == b.octree->nodes.size());
    for (size_t i = 0; i < a.octree->nodes.size(); ++i) {
      const auto& x = a.octree->nodes[i];
      const auto& y = b.octree->nodes[i];
      if (std::memcmp(&x, &y, sizeof(x)) == 0) continue;
      INFO("node " << i << ": level " << int(x.level) << "/" << int(y.level) << " parent " << x.parent_id << "/"
                   << y.parent_id << " count " << x.point_count << "/" << y.point_count << " subtree "
                   << x.subtree_points << "/" << y.subtree_points << " children " << int(x.child_count) << "@"
                   << x.first_child_index << "/" << int(y.child_count) << "@" << y.first_child_index << " mask "
                   << int(x.child_mask) << "/" << int(y.child_mask));
      FAIL("node records differ");
    }
  }
  REQUIRE(got.size() == want.size());
  size_t at = 0;
  while (at < got.size() && got[at] == want[at]) ++at;
  INFO("first differing byte at " << at << " of " << got.size());
  FAIL("files differ");
}

struct Case {
  cnori::OctreeBuildOptions octree;
  uint64_t bucket_points = 0;
  size_t batch_points = size_t{1} << 20;
};

cnori::CnoriIngestResult ingest_like_reference(const std::string& in, size_t scan, const Case& k, const TempDir& dir,
                                               const cnori::LoadOptions& lo = {}) {
  const std::string want = dir.file("want.cnori");
  const std::string got = dir.file("got.cnori");
  cnori::CnoriIngestOptions io;
  io.octree = k.octree;
  io.bucket_points = k.bucket_points;
  io.batch_points = k.batch_points;
  const auto res = cnori::ingest_file_to_cnori(in, lo, scan, got, io);
  // BL-102: the ingest replays its top L levels with the rank-stride LOD sample; the whole-file
  // build gives the same file when told to do the same above level L (even sampling below).
  cnori::OctreeBuildOptions ref_opts = k.octree;
  ref_opts.rank_lod_levels = res.stats.level;
  if (res.ok) write_reference(in, scan, ref_opts, want, lo);
  INFO(in << " scan " << scan << " bucket " << k.bucket_points << " batch " << k.batch_points << " max_node "
          << k.octree.max_node_points << " depth " << k.octree.max_depth);
  INFO("ingest: " << res.error << " | L " << res.stats.level << " buckets " << res.stats.buckets << " largest "
                  << res.stats.largest_bucket << " nodes " << res.stats.node_count);
  REQUIRE(res.ok);
  require_same_file(got, want);
  return res;
}

/// A scene with a dense spot of repeated coordinates, a sparse far cloud and empty octants.
cnori::PointCloud clustered_scene(size_t n, uint32_t seed) {
  cnori::SyntheticSceneOptions o;
  o.point_count = n;
  o.seed = seed;
  o.include_normals = true;
  o.global_origin = {512'345.0, 5'412'678.0, 312.0};
  cnori::PointCloud c = cnori::generate_synthetic_scene(o);
  const size_t base = c.size();
  const size_t extra = n / 5;
  cnori::PointCloud out;
  out.name = "clustered";
  out.global_shift = c.global_shift;
  out.resize_xyz_uninitialized(base + extra);
  out.enable_rgb_uninitialized(base + extra);
  out.enable_normals_uninitialized(base + extra);
  out.enable_intensity_uninitialized(base + extra);
  out.enable_classification_uninitialized(base + extra);
  auto& sf = out.add_scalar_field("Height", base + extra);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> far(-400.0f, -300.0f);
  for (size_t i = 0; i < base + extra; ++i) {
    size_t s = i < base ? i : (i % base);
    float x = c.x[s], y = c.y[s], z = c.z[s];
    if (i >= base) {
      if (i % 3 == 0) {  // a few thousand points on the exact same spot (identical Morton codes)
        x = 1.25f;
        y = -2.5f;
        z = 3.0f;
      } else if (i % 3 == 1) {  // a sparse cloud far away (leaf ancestors above L)
        x = far(rng);
        y = far(rng);
        z = far(rng) * 0.01f;
      }
    }
    out.x[i] = x;
    out.y[i] = y;
    out.z[i] = z;
    out.r[i] = c.r[s];
    out.g[i] = c.g[s];
    out.b[i] = c.b[s];
    out.nx[i] = c.nx[s];
    out.ny[i] = c.ny[s];
    out.nz[i] = c.nz[s];
    out.intensity[i] = c.intensity[s];
    out.classification[i] = c.classification[s];
    sf.values[i] = z * 2.0f;
  }
  sf.recompute_stats();
  out.recompute_bounds();
  return out;
}

cnori::OctreeBuildOptions small_nodes(uint32_t depth = 12) {
  cnori::OctreeBuildOptions o;
  o.max_node_points = 256;
  o.internal_lod_points = 128;
  o.max_depth = depth;
  return o;
}

} // namespace

TEST_CASE("H-27b2: ingest equals load -> build -> save byte for byte (synthetic, forced buckets)", "[h27b2]") {
  TempDir dir;
  const auto scene = clustered_scene(60'000, 3u);
  const std::string ply = dir.file("scene.ply");
  const std::string las = dir.file("scene.las");
  const std::string laz = dir.file("scene.laz");
  std::string err;
  REQUIRE(cnori::save_ply(scene, ply, true, &err));
  REQUIRE(cnori::save_las_laz(scene, las, false, &err));
  REQUIRE(cnori::save_las_laz(scene, laz, true, &err));

  for (const std::string& in : {ply, las, laz}) {
    // Small nodes: a deep tree; buckets from one cell (over budget) to all points.
    for (const uint64_t bucket : {uint64_t{1}, uint64_t{700}, uint64_t{5000}, uint64_t{30000}, uint64_t{0}}) {
      Case k;
      k.octree = small_nodes();
      k.bucket_points = bucket;
      k.batch_points = 7777;
      const auto res = ingest_like_reference(in, 0, k, dir);
      if (bucket == 1) {
        CHECK(res.stats.over_budget);
        CHECK(res.stats.level == 7);
      }
      if (bucket == 0) CHECK(res.stats.buckets == 1);
    }
  }
  // Default octree options; batches of one LAS record are too slow here, 1 and 3 on the PLY prefix.
  Case def;
  def.bucket_points = 9000;
  ingest_like_reference(las, 0, def, dir);
  def.batch_points = 1000;
  ingest_like_reference(ply, 0, def, dir);
}

TEST_CASE("H-27b2: depth-limited trees, a single root and the root as a leaf", "[h27b2]") {
  TempDir dir;
  const auto scene = clustered_scene(40'000, 5u);
  const std::string ply = dir.file("scene.ply");
  std::string err;
  REQUIRE(cnori::save_ply(scene, ply, true, &err));
  for (const uint32_t depth : {0u, 1u, 2u, 3u, 7u, 8u}) {
    for (const uint64_t bucket : {uint64_t{1}, uint64_t{3000}, uint64_t{0}}) {
      Case k;
      k.octree = small_nodes(depth);
      k.bucket_points = bucket;
      const auto res = ingest_like_reference(ply, 0, k, dir);
      CHECK(res.stats.level <= depth);
    }
  }
  // Fewer points than one node: the root is a leaf and keeps them all.
  cnori::PointCloud tiny;
  tiny.resize_xyz_uninitialized(100);
  for (size_t i = 0; i < 100; ++i) {
    tiny.x[i] = static_cast<float>(i);
    tiny.y[i] = 0.5f * static_cast<float>(i % 7);
    tiny.z[i] = 1.0f;
  }
  tiny.recompute_bounds();
  const std::string tp = dir.file("tiny.ply");
  REQUIRE(cnori::save_ply(tiny, tp, true, &err));
  for (const uint64_t bucket : {uint64_t{1}, uint64_t{0}}) {
    Case k;
    k.bucket_points = bucket;
    ingest_like_reference(tp, 0, k, dir);
    k.octree = small_nodes();
    ingest_like_reference(tp, 0, k, dir);
  }
  // One point.
  cnori::PointCloud one;
  one.resize_xyz_uninitialized(1);
  one.x[0] = 3.0f;
  one.y[0] = 4.0f;
  one.z[0] = 5.0f;
  one.recompute_bounds();
  const std::string op = dir.file("one.ply");
  REQUIRE(cnori::save_ply(one, op, true, &err));
  ingest_like_reference(op, 0, Case{}, dir);
}

TEST_CASE("H-27b2: third-party LAS / LAZ, E57 and PLY files ingest like the whole-file path", "[h27b2]") {
  TempDir dir;
  std::vector<std::string> files;
  for (const char* name : {"autzen_trim.las", "autzen_trim.laz", "1815.laz", "point-color-time.las",
                           "point-time-1.4.las.laz", "extrabytes.laz", "rand1_6.las"}) {
    files.push_back(kLas + "/" + name);
  }
  for (const char* rel : {"reference/bunnyDouble.e57", "reference/bunnyInt32.e57", "self/ColouredCubeFloat.e57",
                          "3rdParty/las2e57/ColourRepresentation.e57"}) {
    files.push_back(data_file("e57_thirdparty", rel));
  }
  for (const char* name : {"points_bin.ply", "points_ascii.ply", "tet.ply"}) files.push_back(data_file("ply_thirdparty", name));
  for (const std::string& f : files) {
    for (const uint64_t bucket : {uint64_t{2000}, uint64_t{0}}) {
      Case k;
      k.octree = small_nodes();
      k.bucket_points = bucket;
      k.batch_points = 4096;
      ingest_like_reference(f, 0, k, dir);
    }
    Case def;
    def.bucket_points = 20000;
    ingest_like_reference(f, 0, def, dir);
  }
}

TEST_CASE("H-27b2: every scan of a multi-scan E57 ingests on its own", "[h27b2][e57]") {
  TempDir dir;
  const auto a = clustered_scene(20'000, 7u);
  const auto b = clustered_scene(15'000, 8u);
  auto c = clustered_scene(5'000, 9u);
  c.global_shift = {0.0, 0.0, 0.0};
  const std::string e57 = dir.file("multi.e57");
  std::string err;
  REQUIRE(cnori::save_e57_multi({&a, &b, &c}, e57, &err));
  for (size_t scan = 0; scan < 3; ++scan) {
    Case k;
    k.octree = small_nodes();
    k.bucket_points = 2500;
    k.batch_points = 3000;
    ingest_like_reference(e57, scan, k, dir);
  }
  cnori::CnoriIngestOptions io;
  const auto bad = cnori::ingest_file_to_cnori(e57, {}, 3, dir.file("none.cnori"), io);
  CHECK_FALSE(bad.ok);
  CHECK_FALSE(bad.error.empty());
}

TEST_CASE("H-27b2: cancel or failure leaves an existing file and no temporary files", "[h27b2][cancel]") {
  TempDir dir;
  const auto scene = clustered_scene(30'000, 11u);
  const std::string ply = dir.file("scene.ply");
  std::string err;
  REQUIRE(cnori::save_ply(scene, ply, true, &err));
  const std::string out = dir.file("out.cnori");
  {
    std::ofstream f(cnori::utf8_path(out), std::ios::binary);
    f << "previous contents";
  }
  const auto before = read_all(out);
  const auto listing = dir.entries();

  cnori::CnoriIngestOptions io;
  io.octree = small_nodes();
  io.bucket_points = 3000;
  {  // cancelled before it starts
    cnori::CancellationToken tok;
    tok.cancel();
    const auto res = cnori::ingest_file_to_cnori(ply, {}, 0, out, io, &tok);
    CHECK_FALSE(res.ok);
    CHECK(res.cancelled);
  }
  for (const char* stage : {"Ingest: cell histogram", "Ingest: spill", "Ingest: octree structure", "Ingest: writing columns"}) {
    INFO("cancel at " << stage);
    cnori::CancellationToken tok;
    cnori::ProgressReporter rep([&](float, const std::string& s) {
      if (s == stage) tok.cancel();
    }, 0.0);
    const auto res = cnori::ingest_file_to_cnori(ply, {}, 0, out, io, &tok, &rep);
    CHECK_FALSE(res.ok);
    CHECK(res.cancelled);
    CHECK(read_all(out) == before);
    CHECK(dir.entries() == listing);
  }
  // An empty cloud is refused like save_cnori refuses it.
  cnori::PointCloud empty;
  const std::string ep = dir.file("empty.ply");
  REQUIRE(cnori::save_ply(empty, ep, true, &err));
  const auto res = cnori::ingest_file_to_cnori(ep, {}, 0, out, io);
  CHECK_FALSE(res.ok);
  CHECK(res.error.find("empty") != std::string::npos);
  CHECK(read_all(out) == before);

  // And a successful ingest replaces the file and leaves nothing else behind.
  const auto ok = cnori::ingest_file_to_cnori(ply, {}, 0, out, io);
  REQUIRE(ok.ok);
  CHECK(dir.entries() == std::vector<std::string>{"empty.ply", "out.cnori", "scene.ply"});
  const auto opened = cnori::open_cnori(out);
  REQUIRE(opened.ok);
  CHECK(opened.cloud.size() == scene.size());
}

namespace {

/// A reader whose "file" changes after `stable_passes` rewinds: one point moves to the corner of
/// the bounds no point occupied before (Morton cell 0).
class ChangingReader final : public cnori::PointBatchReader {
public:
  /// `shrink_to`: after the change the file holds only this many points (0: same count).
  ChangingReader(cnori::PointCloud c, int stable_passes, size_t shrink_to = 0)
      : cloud_(std::move(c)), stable_(stable_passes), shrink_(shrink_to) {
    schema_.rgb = false;
  }
  size_t scan_count() const override { return 1; }
  const cnori::PointCloud& prototype(size_t) const override { return proto_; }
  const cnori::PointBatchSchema& schema(size_t) const override { return schema_; }
  uint64_t record_count(size_t) const override { return cloud_.size(); }
  void rewind() override {
    ++passes_;
    at_ = 0;
  }
  bool next(cnori::PointBatch& out, size_t max_points, const cnori::CancellationToken*) override {
    const size_t total = (passes_ > stable_ && shrink_ > 0) ? std::min(shrink_, cloud_.size()) : cloud_.size();
    if (at_ >= total) return false;
    const size_t k = std::min(max_points, total - at_);
    out.scan = 0;
    out.first_record = at_;
    out.record_count = k;
    out.cloud = cnori::PointCloud{};
    out.cloud.resize_xyz_uninitialized(k);
    for (size_t i = 0; i < k; ++i) {
      out.cloud.x[i] = cloud_.x[at_ + i];
      out.cloud.y[i] = cloud_.y[at_ + i];
      out.cloud.z[i] = cloud_.z[at_ + i];
    }
    if (passes_ > stable_ && at_ == 0) {
      out.cloud.x[0] = 0.0f;
      out.cloud.y[0] = 0.0f;
      out.cloud.z[0] = 0.0f;
    }
    at_ += k;
    return true;
  }

private:
  cnori::PointCloud cloud_, proto_;
  cnori::PointBatchSchema schema_;
  int stable_;
  size_t shrink_;
  int passes_ = 0;
  size_t at_ = 0;
};

} // namespace

TEST_CASE("H-27b2 review F-01: a file that changes between passes fails cleanly", "[h27b2]") {
  // Points on three faces of the unit cube, none at the all-minimum corner: Morton cell 0 is empty.
  cnori::PointCloud c;
  const size_t n = 3000;
  c.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    const float u = static_cast<float>(i % 50) / 49.0f * 0.5f + 0.5f;
    const float v = static_cast<float>(i / 50 % 20) / 19.0f;
    const int face = static_cast<int>(i % 3);
    c.x[i] = face == 0 ? 1.0f : (face == 1 ? u : v);
    c.y[i] = face == 1 ? 1.0f : (face == 2 ? u : v);
    c.z[i] = face == 2 ? 1.0f : (face == 0 ? u : v);
  }
  c.x[0] = 0.0f;  // the bounds reach 0 on every axis, but no point sits on (0, 0, 0)
  c.y[1] = 0.0f;
  c.z[2] = 0.0f;
  TempDir dir;
  cnori::CnoriIngestOptions io;
  io.bucket_points = 500;  // L > 0, several buckets
  {  // the spill pass sees a point in a cell the histogram pass did not count: refused
    ChangingReader rd(c, 2);
    const auto res = cnori::ingest_cnori(rd, 0, dir.file("changed.cnori"), io);
    CHECK_FALSE(res.ok);
    CHECK(res.error.find("changed") != std::string::npos);
  }
  // Re-review F-01: the file shrinks after the bounds pass, and stays so for the histogram and the
  // spill. The count must be checked at once (it crashed on an empty file, or wrote past columns).
  for (const size_t shrink : {size_t{1}, size_t{1000}}) {
    INFO("shrinks to " << shrink);
    ChangingReader rd(c, 1, shrink);
    const auto res = cnori::ingest_cnori(rd, 0, dir.file("changed.cnori"), io);
    CHECK_FALSE(res.ok);
    CHECK(res.error.find("point count differs") != std::string::npos);
  }
  // Seen the same by the histogram and the spill (inside the pass-1 bounds), or only after the
  // spill (the source is never read again): consistent data, so the ingest succeeds.
  for (const int stable : {1, 3}) {
    INFO("stable passes " << stable);
    ChangingReader rd(c, stable);
    const auto res = cnori::ingest_cnori(rd, 0, dir.file("changed.cnori"), io);
    CHECK(res.ok);
  }
}

TEST_CASE("H-27b2 review F-03: an unbounded batch size does not shrink the buckets", "[h27b2]") {
  TempDir dir;
  const auto scene = clustered_scene(100'000, 13u);
  const std::string ply = dir.file("scene.ply");
  std::string err;
  REQUIRE(cnori::save_ply(scene, ply, true, &err));
  cnori::CnoriIngestOptions io;
  io.ram_budget_bytes = size_t{256} << 20;  // 120k points need far less
  // A batch size larger than the cloud reserved room for batches that can never be that big
  // (10M x 80 B > the budget, so buckets fell to the 64k floor); SIZE_MAX overflowed the product.
  for (const size_t batch : {size_t{10'000'000}, std::numeric_limits<size_t>::max()}) {
    INFO("batch " << batch);
    io.batch_points = batch;
    const auto res = cnori::ingest_file_to_cnori(ply, {}, 0, dir.file("out.cnori"), io);
    REQUIRE(res.ok);
    CHECK(res.stats.buckets == 1);
    CHECK(res.stats.level == 0);
  }
}
