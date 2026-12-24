#include <napi.h>

#include "cnori/bvh.hpp"
#include "cnori/cache_budget.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/cnori_ingest.hpp"
#include "cnori/cnori_store.hpp"
#include "cnori/file_io.hpp"
#include "cnori/comparison.hpp"
#include "cnori/geospatial_io.hpp"
#include "cnori/gpu_adapters.hpp"
#include "cnori/gpu_tile.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/interactive_tools.hpp"
#include "cnori/io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/octree.hpp"
#include "cnori/platform.hpp"
#include "cnori/processing.hpp"
#include "cnori/reconstruction.hpp"
#include "cnori/registration.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/simd_probe.hpp"
#include "cnori/synthetic.hpp"
#include "cnori/system_info.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <optional>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

Napi::Object aabb3f_to_js(Napi::Env env, const cnori::AABB3f& b) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("minX", Napi::Number::New(env, b.min_x));
  o.Set("minY", Napi::Number::New(env, b.min_y));
  o.Set("minZ", Napi::Number::New(env, b.min_z));
  o.Set("maxX", Napi::Number::New(env, b.max_x));
  o.Set("maxY", Napi::Number::New(env, b.max_y));
  o.Set("maxZ", Napi::Number::New(env, b.max_z));
  o.Set("valid", Napi::Boolean::New(env, b.valid));
  return o;
}

Napi::Object aabb3d_to_js(Napi::Env env, const cnori::AABB3d& b) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("minX", Napi::Number::New(env, b.min_x));
  o.Set("minY", Napi::Number::New(env, b.min_y));
  o.Set("minZ", Napi::Number::New(env, b.min_z));
  o.Set("maxX", Napi::Number::New(env, b.max_x));
  o.Set("maxY", Napi::Number::New(env, b.max_y));
  o.Set("maxZ", Napi::Number::New(env, b.max_z));
  o.Set("valid", Napi::Boolean::New(env, b.valid));
  return o;
}

Napi::Object cloud_summary_to_js(Napi::Env env, const cnori::CloudSummary& s) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("id", Napi::Number::New(env, s.id));
  o.Set("name", Napi::String::New(env, s.name));
  o.Set("sourcePath", Napi::String::New(env, s.source_path));
  o.Set("crsWkt", Napi::String::New(env, s.crs_wkt));
  if (s.linear_unit_code != 0) o.Set("linearUnitCode", Napi::Number::New(env, s.linear_unit_code));
  if (s.las_not_kept != 0) {
    using Meta = cnori::LasMetadata;
    Napi::Array lost = Napi::Array::New(env);
    const auto add = [&](Meta::NotKept bit, const char* name) {
      if (s.las_not_kept & bit) lost.Set(lost.Length(), Napi::String::New(env, name));
    };
    add(Meta::NirBand, "nir");
    add(Meta::FineColor, "fineColor");
    add(Meta::OtherRecords, "records");
    o.Set("lasNotKept", lost);
  }
  o.Set("pointCount", Napi::Number::New(env, static_cast<double>(s.point_count)));
  o.Set("memoryBytes", Napi::Number::New(env, static_cast<double>(s.memory_bytes)));
  o.Set("version", Napi::Number::New(env, static_cast<double>(s.version)));

  Napi::Array shift = Napi::Array::New(env, 3);
  shift.Set(0u, Napi::Number::New(env, s.global_shift[0]));
  shift.Set(1u, Napi::Number::New(env, s.global_shift[1]));
  shift.Set(2u, Napi::Number::New(env, s.global_shift[2]));
  o.Set("globalShift", shift);

  o.Set("localBounds", aabb3f_to_js(env, s.local_bounds));
  o.Set("globalBounds", aabb3d_to_js(env, s.global_bounds));
  o.Set("hasRgb", Napi::Boolean::New(env, s.has_rgb));
  o.Set("hasNormals", Napi::Boolean::New(env, s.has_normals));
  o.Set("hasIntensity", Napi::Boolean::New(env, s.has_intensity));
  o.Set("hasClassification", Napi::Boolean::New(env, s.has_classification));
  o.Set("hasLabels", Napi::Boolean::New(env, s.has_labels));
  o.Set("hasSensorPose", Napi::Boolean::New(env, s.has_sensor_pose));
  o.Set("gridCols", Napi::Number::New(env, s.grid_cols));
  o.Set("gridRows", Napi::Number::New(env, s.grid_rows));

  Napi::Array sf_names = Napi::Array::New(env, s.scalar_field_names.size());
  for (size_t i = 0; i < s.scalar_field_names.size(); ++i) {
    sf_names.Set(static_cast<uint32_t>(i), Napi::String::New(env, s.scalar_field_names[i]));
  }
  o.Set("scalarFieldNames", sf_names);
  return o;
}

struct ProgressPayload {
  float progress01;
  std::string stage;
};

// -----------------------------------------------------------------------------
// H-02 / H-03: Ambient job binding (real cancellation + real progress)
//
// The native host calls `beginJob(onProgress?)` immediately before invoking an
// `*Async` export. The first job that export acquires (`acquire_job`) adopts the
// bound id/token, so `cancelJob(id)` reaches the worker's CancellationToken and
// progress reported through `job_reporter(id)` reaches `onProgress`.
// `endPendingJob()` releases a binding that the export did not consume and tells
// the host the call was not cancellable. All of these run on the JS thread except
// ProgressSink::emit, which is thread-safe (ThreadSafeFunction).
// -----------------------------------------------------------------------------

class ProgressSink {
public:
  explicit ProgressSink(Napi::ThreadSafeFunction tsfn) : tsfn_(std::move(tsfn)) {}
  ~ProgressSink() { tsfn_.Release(); }
  ProgressSink(const ProgressSink&) = delete;
  ProgressSink& operator=(const ProgressSink&) = delete;

  void emit(float progress01, const std::string& stage) {
    auto* payload = new ProgressPayload{progress01, stage};
    if (tsfn_.NonBlockingCall(payload, &ProgressSink::deliver) != napi_ok) {
      delete payload;
    }
  }

private:
  static void deliver(Napi::Env env, Napi::Function cb, ProgressPayload* raw) {
    std::unique_ptr<ProgressPayload> data(raw);
    if (env == nullptr || cb == nullptr) return;  // teardown: only free the payload
    try {
      cb.Call({Napi::Number::New(env, data->progress01), Napi::String::New(env, data->stage)});
    } catch (const Napi::Error&) {
      // A throwing progress listener must not unwind through the TSFN dispatcher.
    }
  }

  Napi::ThreadSafeFunction tsfn_;
};

std::mutex g_job_sink_mtx;
std::unordered_map<uint32_t, std::shared_ptr<ProgressSink>> g_job_sinks;
// Test hook (beginJob option `cancelAtProgress`), guarded by g_job_sink_mtx: job id -> threshold.
std::unordered_map<uint32_t, float> g_job_cancel_at;
uint32_t g_pending_job_id = 0;  // JS-thread only
std::shared_ptr<cnori::CancellationToken> g_pending_job_token;  // JS-thread only

/// Returns the job bound by the last `beginJob()` call if present, else creates an unbound job.
uint32_t acquire_job(std::shared_ptr<cnori::CancellationToken>& out_token) {
  if (g_pending_job_id != 0 && g_pending_job_token) {
    const uint32_t id = g_pending_job_id;
    out_token = std::move(g_pending_job_token);
    g_pending_job_id = 0;
    g_pending_job_token.reset();
    return id;
  }
  auto& reg = cnori::CloudRegistry::global();
  return reg.create_job_token(out_token);
}

/// Releases the job's cancellation token and its progress sink.
void end_job(uint32_t job_id) {
  auto& reg = cnori::CloudRegistry::global();
  reg.release_job_token(job_id);
  std::shared_ptr<ProgressSink> sink;
  {
    std::lock_guard<std::mutex> lock(g_job_sink_mtx);
    auto it = g_job_sinks.find(job_id);
    if (it != g_job_sinks.end()) {
      sink = std::move(it->second);
      g_job_sinks.erase(it);
    }
    g_job_cancel_at.erase(job_id);
  }
  // `sink` released here (or later by a still-running reporter copy); Release() is thread-safe.
}

/// Throttled (<= 20 Hz) reporter forwarding to the job's progress sink, if one was bound.
cnori::ProgressReporter job_reporter(uint32_t job_id) {
  std::shared_ptr<ProgressSink> sink;
  float cancel_at = -1.0f;
  {
    std::lock_guard<std::mutex> lock(g_job_sink_mtx);
    auto it = g_job_sinks.find(job_id);
    if (it != g_job_sinks.end()) sink = it->second;
    auto ct = g_job_cancel_at.find(job_id);
    if (ct != g_job_cancel_at.end()) cancel_at = ct->second;
  }
  if (cancel_at >= 0.0f) {
    // Test hook: cancel the job's own token on the worker thread at the first report at or above
    // the threshold, so a cancel-mid-flight test does not depend on timing. Unthrottled, so a
    // short stage still reaches its threshold.
    return cnori::ProgressReporter(
        [sink, job_id, cancel_at](float p, const std::string& stage) {
          if (p >= cancel_at) cnori::CloudRegistry::global().cancel_job(job_id);
          if (sink) sink->emit(std::clamp(p, 0.0f, 1.0f), stage);
        },
        0.0);
  }
  if (!sink) return cnori::ProgressReporter(nullptr);
  return cnori::ProgressReporter(
      [sink](float p, const std::string& stage) { sink->emit(std::clamp(p, 0.0f, 1.0f), stage); }, 0.05);
}

/// beginJob(onProgress?: (progress01: number, stage: string) => void, options?: { cancelAtProgress?: number }): number
/// `cancelAtProgress` is a test hook (deterministic cancel-mid-flight); the engine host never passes it.
Napi::Value BeginJob(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (g_pending_job_id != 0) {
    end_job(g_pending_job_id);  // stale binding that was never consumed
    g_pending_job_id = 0;
    g_pending_job_token.reset();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  auto& reg = cnori::CloudRegistry::global();
  const uint32_t id = reg.create_job_token(token);
  if (info.Length() >= 1 && info[0].IsFunction()) {
    auto tsfn = Napi::ThreadSafeFunction::New(env, info[0].As<Napi::Function>(), "cnori_job_progress", 0, 1);
    std::lock_guard<std::mutex> lock(g_job_sink_mtx);
    g_job_sinks[id] = std::make_shared<ProgressSink>(std::move(tsfn));
  }
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("cancelAtProgress") && o.Get("cancelAtProgress").IsNumber()) {
      const float t = o.Get("cancelAtProgress").As<Napi::Number>().FloatValue();
      std::lock_guard<std::mutex> lock(g_job_sink_mtx);
      g_job_cancel_at[id] = std::clamp(t, 0.0f, 1.0f);
    }
  }
  g_pending_job_id = id;
  g_pending_job_token = std::move(token);
  return Napi::Number::New(env, id);
}

/// endPendingJob(): boolean — true if the last beginJob() binding was NOT consumed (call not cancellable).
Napi::Value EndPendingJob(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (g_pending_job_id == 0) return Napi::Boolean::New(env, false);
  end_job(g_pending_job_id);
  g_pending_job_id = 0;
  g_pending_job_token.reset();
  return Napi::Boolean::New(env, true);
}

/// getJobStats(): { tokens, progressSinks } — live job bookkeeping (leak detection in tests).
Napi::Value GetJobStats(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  size_t sinks = 0;
  {
    std::lock_guard<std::mutex> lock(g_job_sink_mtx);
    sinks = g_job_sinks.size();
  }
  Napi::Object o = Napi::Object::New(env);
  o.Set("tokens", Napi::Number::New(env, static_cast<double>(cnori::CloudRegistry::global().job_count())));
  o.Set("progressSinks", Napi::Number::New(env, static_cast<double>(sinks)));
  return o;
}

Napi::Object cache_stats_to_js(Napi::Env env) {
  const auto s = cnori::CacheBudget::global().stats();
  Napi::Object o = Napi::Object::New(env);
  o.Set("limitBytes", Napi::Number::New(env, static_cast<double>(s.limit_bytes)));
  o.Set("usedBytes", Napi::Number::New(env, static_cast<double>(s.used_bytes)));
  o.Set("evictions", Napi::Number::New(env, static_cast<double>(s.evictions)));
  o.Set("caches", Napi::Number::New(env, static_cast<double>(s.caches)));
  return o;
}

/// H-09: setCacheBudget(bytes) — RAM budget shared by the KD-tree and packed-tile caches; evicts
/// down to it at once. Returns getCacheStats().
Napi::Value SetCacheBudget(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected budget bytes").ThrowAsJavaScriptException();
    return env.Undefined();
  }
  const double v = info[0].As<Napi::Number>().DoubleValue();
  if (!(v >= 0.0) || v > 1e15) {
    Napi::RangeError::New(env, "Cache budget must be 0..1e15 bytes").ThrowAsJavaScriptException();
    return env.Undefined();
  }
  cnori::CacheBudget::global().set_limit(static_cast<size_t>(v));
  return cache_stats_to_js(env);
}

/// getCacheStats(): { limitBytes, usedBytes, evictions, caches }
Napi::Value GetCacheStats(const Napi::CallbackInfo& info) { return cache_stats_to_js(info.Env()); }

/// getRegistryStats(): { clouds, octrees, meshes, rasters } — live registry entries (H-07 leak tests).
Napi::Value GetRegistryStats(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const auto c = cnori::CloudRegistry::global().counts();
  Napi::Object o = Napi::Object::New(env);
  o.Set("clouds", Napi::Number::New(env, static_cast<double>(c.clouds)));
  o.Set("octrees", Napi::Number::New(env, static_cast<double>(c.octrees)));
  o.Set("meshes", Napi::Number::New(env, static_cast<double>(c.meshes)));
  o.Set("rasters", Napi::Number::New(env, static_cast<double>(c.rasters)));
  // H-28: versions retained for undo / redo.
  const auto h = cnori::CloudRegistry::global().history_stats();
  o.Set("retainedVersions", Napi::Number::New(env, static_cast<double>(h.versions)));
  o.Set("retainedVersionBytes", Napi::Number::New(env, static_cast<double>(h.bytes)));
  o.Set("versionEvictions", Napi::Number::New(env, static_cast<double>(h.evictions)));
  return o;
}

// -----------------------------------------------------------------------------
// H-04: Generic promise-returning AsyncWorker for formerly synchronous heavy calls.
// `exec` runs on a libuv worker thread (must not touch Napi values); `to_js` runs on
// the JS thread. Output ArrayBuffers may be allocated on the JS thread *before*
// queueing, kept alive via `keep_alive`, and filled from `exec` (zero extra copy).
// -----------------------------------------------------------------------------

template <typename R>
class LambdaWorker final : public Napi::AsyncWorker {
public:
  using Exec = std::function<R()>;
  using ToJs = std::function<Napi::Value(Napi::Env, R&)>;

  LambdaWorker(Napi::Env env, const char* name, Exec exec, ToJs to_js)
      : Napi::AsyncWorker(env, name),
        deferred_(Napi::Promise::Deferred::New(env)),
        exec_(std::move(exec)),
        to_js_(std::move(to_js)) {}

  Napi::Promise promise() const { return deferred_.Promise(); }

  void Execute() override {
    try {
      result_ = exec_();
    } catch (const std::exception& e) {
      SetError(e.what());
    } catch (...) {
      SetError("Unknown native error");
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    try {
      deferred_.Resolve(to_js_(env, result_));
    } catch (const Napi::Error& e) {
      deferred_.Reject(e.Value());
    } catch (const std::exception& e) {
      deferred_.Reject(Napi::Error::New(env, e.what()).Value());
    }
  }

  void OnError(const Napi::Error& e) override { deferred_.Reject(e.Value()); }

private:
  Napi::Promise::Deferred deferred_;
  Exec exec_;
  ToJs to_js_;
  R result_{};
};

template <typename R>
Napi::Value queue_lambda(
    Napi::Env env,
    const char* name,
    typename LambdaWorker<R>::Exec exec,
    typename LambdaWorker<R>::ToJs to_js) {
  auto* worker = new LambdaWorker<R>(env, name, std::move(exec), std::move(to_js));
  Napi::Promise promise = worker->promise();
  worker->Queue();
  return promise;
}

/// Keeps a JS-thread-allocated ArrayBuffer alive while a worker fills it. The reference is
/// only ever destroyed on the JS thread (it lives in the `to_js` lambda owned by the worker).
using BufRef = std::shared_ptr<Napi::Reference<Napi::ArrayBuffer>>;
BufRef persist_buffer(Napi::ArrayBuffer ab) {
  return std::make_shared<Napi::Reference<Napi::ArrayBuffer>>(Napi::Persistent(ab));
}

Napi::Value rejected(Napi::Env env, const std::string& message) {
  auto deferred = Napi::Promise::Deferred::New(env);
  deferred.Reject(Napi::Error::New(env, message).Value());
  return deferred.Promise();
}

// -----------------------------------------------------------------------------
// ADR-0002 / H-05: operations never mutate a registered cloud or mesh. They copy the snapshot they
// read (columns are shared copy-on-write), edit the private copy, and commit it over that snapshot.
// A commit loses against a concurrent commit instead of silently overwriting it.
// -----------------------------------------------------------------------------

constexpr const char* kCommitConflictMessage =
    "The data was changed by another operation while this one was running, so this result was "
    "discarded and nothing was modified. Run the operation again.";

// -----------------------------------------------------------------------------
// H-03b: one cancellation contract for every job worker. A cancelled job rejects with the
// `[cancelled] ` prefix (src/shared/engineProtocol.ts) and adds or commits nothing: the token is
// checked once more after the algorithm and before any registry write. If the cancel arrives
// after that check, the job completes normally (it lost the race to the commit).
// -----------------------------------------------------------------------------

constexpr const char* kCancelledPrefix = "[cancelled] ";

std::string cancelled_message(const char* op) { return std::string(kCancelledPrefix) + op + " was cancelled"; }

/// Marks `res` as cancelled if the algorithm said so or the token fired. Returns true if the
/// worker must stop (cancelled or failed) instead of writing to the registry.
template <typename R>
bool stop_before_commit(R& res, const std::shared_ptr<cnori::CancellationToken>& token) {
  if (res.cancelled || (token && token->is_cancelled())) {
    res.ok = false;
    res.cancelled = true;
  }
  return !res.ok;
}

/// The rejection message for a failed or cancelled result.
template <typename R>
std::string failure_message(const R& res, const char* op) {
  if (res.cancelled) return cancelled_message(op);
  return res.error.empty() ? std::string(op) + " failed" : res.error;
}

/// Base for job-capable workers (H-02/H-03b): acquires the job binding on the JS thread when the
/// worker is created and releases it exactly once: on whichever of OnOK / OnError runs, or in the
/// destructor if neither did (a worker destroyed without completing, e.g. a failed Queue()).
class JobWorker : public Napi::AsyncWorker {
public:
  ~JobWorker() override { finish_job(); }

protected:
  JobWorker(Napi::Env env, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), deferred_(deferred) {
    job_id_ = acquire_job(token_);
  }

  /// Builds the JS result or rejects; called on the JS thread after Execute.
  virtual void Resolve(Napi::Env env) = 0;

  void reject(Napi::Env env, const std::string& msg) { deferred_.Reject(Napi::Error::New(env, msg).Value()); }

  uint32_t job_id_ = 0;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;

private:
  void finish_job() {
    if (job_ended_) return;
    job_ended_ = true;
    end_job(job_id_);
  }
  void OnOK() final {
    finish_job();
    Resolve(Env());
  }
  void OnError(const Napi::Error& e) final {
    finish_job();
    deferred_.Reject(e.Value());
  }

  bool job_ended_ = false;
};

/// Outcome of a file write, shaped for stop_before_commit / failure_message.
struct WriteOutcome {
  bool ok = false;
  bool cancelled = false;
  std::string error;
};

/// Runs a writer `bool(std::string* err, const CancellationToken*, ProgressReporter*)` as a job step.
template <typename Fn>
WriteOutcome run_write(const std::shared_ptr<cnori::CancellationToken>& token, cnori::ProgressReporter* reporter, Fn&& fn) {
  WriteOutcome out;
  out.ok = fn(&out.error, token.get(), reporter);
  // Writers re-check the token right before their atomic rename. Once the rename happened the
  // save is complete, so a cancel that arrives later must not report a replaced file as cancelled.
  if (!out.ok && token && token->is_cancelled()) out.cancelled = true;
  return out;
}

/// Delta operations (transforms) re-apply onto a newer head this many times before giving up.
constexpr int kTransformRebaseAttempts = 16;

/// Returns "" on success, otherwise a user-facing error.
std::string commit_cloud(uint32_t id, const cnori::CloudVersionPtr& base, cnori::PointCloud&& next) {
  switch (cnori::CloudRegistry::global().commit(id, base, std::move(next))) {
    case cnori::CommitStatus::Committed: return {};
    case cnori::CommitStatus::NotFound: return "The cloud was deleted while the operation was running.";
    case cnori::CommitStatus::Conflict: return kCommitConflictMessage;
  }
  return kCommitConflictMessage;
}

std::string commit_mesh(uint32_t id, const cnori::MeshVersionPtr& base, cnori::TriangleMesh&& next) {
  switch (cnori::CloudRegistry::global().commit_mesh(id, base, std::move(next))) {
    case cnori::CommitStatus::Committed: return {};
    case cnori::CommitStatus::NotFound: return "The mesh was deleted while the operation was running.";
    case cnori::CommitStatus::Conflict: return kCommitConflictMessage;
  }
  return kCommitConflictMessage;
}

bool parse_entity_transform(Napi::Env env, const Napi::Value& v, cnori::EntityTransform& out) {
  out.reset();
  if (v.IsUndefined() || v.IsNull()) return true;
  std::array<double, 16> m{};
  bool ok = v.IsArray() && v.As<Napi::Array>().Length() == 16;
  for (uint32_t i = 0; ok && i < 16; ++i) {
    const Napi::Value e = v.As<Napi::Array>().Get(i);
    ok = e.IsNumber() && std::isfinite(m[i] = e.As<Napi::Number>().DoubleValue());
  }
  if (!ok) {
    Napi::TypeError::New(env, "Expected a 16-element row-major entity transform, or null").ThrowAsJavaScriptException();
    return false;
  }
  out = m;
  return true;
}

/// BL-086: optional entity transform argument `idx` (16 numbers, row-major). null / undefined means
/// "shown where its data is". Anything else is refused: ignoring it would compute on wrong positions.
bool parse_entity_transform(const Napi::CallbackInfo& info, size_t idx, cnori::EntityTransform& out) {
  return parse_entity_transform(info.Env(), info.Length() > idx ? info[idx] : info.Env().Undefined(), out);
}

/// Runs a distance on `target` placed as shown and moves only the new fields onto its own points.
template <typename Fn>
cnori::PointCloud with_fields_computed_as_shown(
    const cnori::CloudVersionPtr& target, const cnori::EntityTransform& entity, Fn&& compute) {
  cnori::PointCloud work = *cnori::placed_as_shown(target, entity);
  compute(work);
  if (!entity) return work;
  cnori::PointCloud next = *target;
  next.scalar_fields = std::move(work.scalar_fields);
  return next;
}

class LoadCloudWorker : public Napi::AsyncWorker {
public:
  LoadCloudWorker(
      Napi::Env env,
      std::string path,
      cnori::LoadOptions opts,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        path_(std::move(path)),
        opts_(opts),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);

    result_ = cnori::load_point_cloud(path_, opts_, token_.get(), &reporter);
    if (!stop_before_commit(result_, token_)) {
      summaries_.reserve(result_.clouds.size());
      for (auto& c : result_.clouds) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(c));
        summaries_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
      result_.clouds.clear();
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();

    if (!result_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(result_, "Loading cloud")).Value());
      return;
    }

    Napi::Object out = Napi::Object::New(env);
    Napi::Array arr = Napi::Array::New(env, summaries_.size());
    for (size_t i = 0; i < summaries_.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, summaries_[i]));
    }
    out.Set("clouds", arr);
    out.Set("elapsedMs", Napi::Number::New(env, result_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  std::string path_;
  cnori::LoadOptions opts_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::LoadResult result_;
  std::vector<cnori::CloudSummary> summaries_;
};

class GenerateSyntheticWorker : public Napi::AsyncWorker {
public:
  GenerateSyntheticWorker(
      Napi::Env env,
      cnori::SyntheticSceneOptions opts,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        opts_(opts),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    cnori::PointCloud cloud = cnori::generate_synthetic_scene(opts_, token_.get(), &reporter);
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
    if (token_->is_cancelled()) {
      cancelled_ = true;
      return;
    }
    const uint32_t id = cnori::CloudRegistry::global().add(std::move(cloud));
    summary_ = cnori::CloudRegistry::global().summarize(id);
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (cancelled_) {
      deferred_.Reject(Napi::Error::New(env, cancelled_message("Synthetic generation")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    out.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::SyntheticSceneOptions opts_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::CloudSummary summary_;
  double elapsed_ms_ = 0.0;
  bool cancelled_ = false;
};

class SaveCloudWorker : public JobWorker {
public:
  SaveCloudWorker(Napi::Env env, cnori::CloudVersionPtr cloud, std::string path, cnori::SaveOptions opts,
                  Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), cloud_(std::move(cloud)), path_(std::move(path)), opts_(opts) {}

  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    res_ = run_write(token_, &reporter, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      return cnori::save_point_cloud(*cloud_, path_, opts_, err, c, r);
    });
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }

  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Save"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("ok", Napi::Boolean::New(env, true));
    out.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(out);
  }

private:
  cnori::CloudVersionPtr cloud_;
  std::string path_;
  cnori::SaveOptions opts_;
  WriteOutcome res_;
  double elapsed_ms_ = 0.0;
};

Napi::Value GetSystemInfo(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const cnori::SystemInfo& sys = cnori::get_system_info();

  Napi::Object out = Napi::Object::New(env);
  out.Set("cpuBrand", Napi::String::New(env, sys.cpu_brand));
  out.Set("logicalCores", Napi::Number::New(env, sys.logical_cores));
  out.Set("totalRamBytes", Napi::Number::New(env, static_cast<double>(sys.total_ram_bytes)));
  out.Set("simdLevel", Napi::String::New(env, cnori::simd_level_to_string(sys.simd_level)));
  out.Set("addonVersion", Napi::String::New(env, CNORI_VERSION));
#if defined(CNORI_CRT_STATIC)
  out.Set("crtStatic", Napi::Boolean::New(env, true));
#else
  out.Set("crtStatic", Napi::Boolean::New(env, false));
#endif

  Napi::Object isa = Napi::Object::New(env);
  isa.Set("sse2", Napi::Boolean::New(env, sys.isa.sse2));
  isa.Set("sse42", Napi::Boolean::New(env, sys.isa.sse42));
  isa.Set("avx", Napi::Boolean::New(env, sys.isa.avx));
  isa.Set("avx2", Napi::Boolean::New(env, sys.isa.avx2));
  isa.Set("fma3", Napi::Boolean::New(env, sys.isa.fma3));
  isa.Set("bmi1", Napi::Boolean::New(env, sys.isa.bmi1));
  isa.Set("bmi2", Napi::Boolean::New(env, sys.isa.bmi2));
  isa.Set("fastPdep", Napi::Boolean::New(env, sys.isa.fast_pdep));
  isa.Set("avx512f", Napi::Boolean::New(env, sys.isa.avx512f));
  isa.Set("neon", Napi::Boolean::New(env, sys.isa.neon));
  out.Set("isa", isa);
  out.Set("cpuVendor", Napi::String::New(env, sys.cpu_vendor));
  out.Set("cpuFamily", Napi::Number::New(env, sys.cpu_family));
  out.Set("mortonKernel", Napi::String::New(env, cnori::morton_kernel_name(cnori::active_morton_kernel())));

  // H-20: real adapter memory (WebGPU does not expose it).
  const auto adapters = cnori::enumerate_gpu_adapters();
  Napi::Array gpus = Napi::Array::New(env, adapters.size());
  for (uint32_t i = 0; i < adapters.size(); ++i) {
    const auto& a = adapters[i];
    Napi::Object g = Napi::Object::New(env);
    g.Set("vendorId", Napi::Number::New(env, a.vendor_id));
    g.Set("deviceId", Napi::Number::New(env, a.device_id));
    g.Set("description", Napi::String::New(env, a.description));
    g.Set("dedicatedVideoMemory", Napi::Number::New(env, static_cast<double>(a.dedicated_video_memory)));
    g.Set("sharedSystemMemory", Napi::Number::New(env, static_cast<double>(a.shared_system_memory)));
    gpus.Set(i, g);
  }
  out.Set("gpuAdapters", gpus);

  return out;
}

Napi::Value ComputeMinMax(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsTypedArray()) {
    Napi::TypeError::New(env, "Expected a Float32Array").ThrowAsJavaScriptException();
    return env.Null();
  }

  Napi::TypedArray ta = info[0].As<Napi::TypedArray>();
  if (ta.TypedArrayType() != napi_float32_array) {
    Napi::TypeError::New(env, "Expected a Float32Array").ThrowAsJavaScriptException();
    return env.Null();
  }

  Napi::Float32Array f32 = info[0].As<Napi::Float32Array>();
  const float* ptr = f32.Data();
  const size_t count = f32.ElementLength();

  const auto t0 = std::chrono::steady_clock::now();
  const cnori::MinMaxResult res = cnori::compute_minmax_f32(ptr, count);
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

  Napi::Object out = Napi::Object::New(env);
  out.Set("min", Napi::Number::New(env, res.min_val));
  out.Set("max", Napi::Number::New(env, res.max_val));
  out.Set("valid", Napi::Boolean::New(env, res.valid));
  out.Set("simdPath", Napi::String::New(env, res.simd_path));
  out.Set("elapsedUs", Napi::Number::New(env, elapsed_us));
  out.Set("count", Napi::Number::New(env, static_cast<double>(count)));
  return out;
}

Napi::Value CreateZeroCopyTestSpiral(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected pointCount number").ThrowAsJavaScriptException();
    return env.Null();
  }

  const int64_t raw_count = info[0].As<Napi::Number>().Int64Value();
  if (raw_count <= 0 || raw_count > 10'000'000) {
    Napi::RangeError::New(env, "pointCount must be between 1 and 10,000,000").ThrowAsJavaScriptException();
    return env.Null();
  }

  const size_t point_count = static_cast<size_t>(raw_count);
  const size_t float_count = point_count * 6;
  const size_t byte_len = float_count * sizeof(float);

  Napi::ArrayBuffer ab = Napi::ArrayBuffer::New(env, byte_len);
  float* raw_buf = static_cast<float*>(ab.Data());
  if (raw_buf == nullptr) {
    Napi::Error::New(env, "Out of memory allocating ArrayBuffer backing store").ThrowAsJavaScriptException();
    return env.Null();
  }

  cnori::generate_test_spiral_points(raw_buf, point_count);
  return Napi::Float32Array::New(env, float_count, ab, 0);
}

Napi::Value TestSpiralAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const int64_t raw = info.Length() >= 1 && info[0].IsNumber() ? info[0].As<Napi::Number>().Int64Value() : 0;
  if (raw <= 0 || raw > 10'000'000) return rejected(env, "pointCount must be between 1 and 10,000,000");
  const size_t point_count = static_cast<size_t>(raw);
  const size_t float_count = point_count * 6;
  Napi::ArrayBuffer ab = Napi::ArrayBuffer::New(env, float_count * sizeof(float));
  float* dst = static_cast<float*>(ab.Data());
  BufRef ref = persist_buffer(ab);
  return queue_lambda<int>(
      env, "cnori_test_spiral",
      [dst, point_count]() -> int {
        cnori::generate_test_spiral_points(dst, point_count);
        return 0;
      },
      [ref, float_count](Napi::Env e, int&) -> Napi::Value {
        return Napi::Float32Array::New(e, float_count, ref->Value(), 0);
      });
}

struct MinMaxProbe {
  cnori::MinMaxResult res;
  double elapsed_us;
  size_t count;
};

Napi::Value SimdMinMaxProbeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const int64_t raw = info.Length() >= 1 && info[0].IsNumber() ? info[0].As<Napi::Number>().Int64Value() : 0;
  if (raw <= 0 || raw > 10'000'000) return rejected(env, "pointCount must be between 1 and 10,000,000");
  const size_t point_count = static_cast<size_t>(raw);
  return queue_lambda<MinMaxProbe>(
      env, "cnori_minmax_probe",
      [point_count]() -> MinMaxProbe {
        std::vector<float> buf(point_count * 6);
        cnori::generate_test_spiral_points(buf.data(), point_count);
        const auto t0 = std::chrono::steady_clock::now();
        const cnori::MinMaxResult res = cnori::compute_minmax_f32(buf.data(), buf.size());
        const auto t1 = std::chrono::steady_clock::now();
        return MinMaxProbe{res, std::chrono::duration<double, std::micro>(t1 - t0).count(), buf.size()};
      },
      [](Napi::Env e, MinMaxProbe& p) -> Napi::Value {
        Napi::Object out = Napi::Object::New(e);
        out.Set("min", Napi::Number::New(e, p.res.min_val));
        out.Set("max", Napi::Number::New(e, p.res.max_val));
        out.Set("valid", Napi::Boolean::New(e, p.res.valid));
        out.Set("simdPath", Napi::String::New(e, p.res.simd_path));
        out.Set("elapsedUs", Napi::Number::New(e, p.elapsed_us));
        out.Set("count", Napi::Number::New(e, static_cast<double>(p.count)));
        return out;
      });
}

/// LoadOptions from argument `idx` (`{ autoGlobalShift?, applyPtxTransform?, skipPtxEmptyPoints? }`).
cnori::LoadOptions load_options_from(const Napi::CallbackInfo& info, size_t idx) {
  cnori::LoadOptions opts{};
  if (info.Length() > idx && info[idx].IsObject()) {
    Napi::Object o = info[idx].As<Napi::Object>();
    if (o.Has("autoGlobalShift")) opts.auto_global_shift = o.Get("autoGlobalShift").ToBoolean().Value();
    if (o.Has("applyPtxTransform")) opts.apply_ptx_transform = o.Get("applyPtxTransform").ToBoolean().Value();
    if (o.Has("skipPtxEmptyPoints")) opts.skip_ptx_empty_points = o.Get("skipPtxEmptyPoints").ToBoolean().Value();
  }
  return opts;
}

Napi::Value LoadCloudAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath string").ThrowAsJavaScriptException();
    return env.Null();
  }

  std::string path = info[0].As<Napi::String>().Utf8Value();
  const cnori::LoadOptions opts = load_options_from(info, 1);

  // Progress is delivered through the ambient job binding (beginJob), not a per-call callback.
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto deferred = Napi::Promise::Deferred::New(env);

  auto* worker = new LoadCloudWorker(env, std::move(path), opts, job_id, std::move(token), deferred);
  worker->Queue();

  Napi::Object handle = Napi::Object::New(env);
  handle.Set("jobId", Napi::Number::New(env, job_id));
  handle.Set("promise", deferred.Promise());
  return handle;
}

Napi::Value GenerateSyntheticCloudAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  cnori::SyntheticSceneOptions opts{};
  if (info.Length() >= 1 && info[0].IsObject()) {
    Napi::Object o = info[0].As<Napi::Object>();
    if (o.Has("pointCount")) {
      const int64_t pc = o.Get("pointCount").ToNumber().Int64Value();
      opts.point_count = static_cast<size_t>(std::clamp<int64_t>(pc, 1, 200'000'000));
    }
    if (o.Has("seed")) opts.seed = o.Get("seed").ToNumber().Uint32Value();
    if (o.Has("includeRgb")) opts.include_rgb = o.Get("includeRgb").ToBoolean().Value();
    if (o.Has("includeIntensity")) opts.include_intensity = o.Get("includeIntensity").ToBoolean().Value();
    if (o.Has("includeNormals")) opts.include_normals = o.Get("includeNormals").ToBoolean().Value();
  }

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto deferred = Napi::Promise::Deferred::New(env);

  auto* worker = new GenerateSyntheticWorker(env, opts, job_id, std::move(token), deferred);
  worker->Queue();

  Napi::Object handle = Napi::Object::New(env);
  handle.Set("jobId", Napi::Number::New(env, job_id));
  handle.Set("promise", deferred.Promise());
  return handle;
}

Napi::Value SaveCloudAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Expected (cloudId, filePath)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t id = info[0].As<Napi::Number>().Uint32Value();
  std::string path = info[1].As<Napi::String>().Utf8Value();
  cnori::SaveOptions opts{};
  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object o = info[2].As<Napi::Object>();
    if (o.Has("binary")) opts.binary = o.Get("binary").ToBoolean().Value();
  }

  auto cloud = cnori::CloudRegistry::global().get(id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }

  auto* worker = new SaveCloudWorker(env, std::move(cloud), std::move(path), opts, deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value CancelJob(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return Napi::Boolean::New(env, false);
  const uint32_t job_id = info[0].As<Napi::Number>().Uint32Value();
  return Napi::Boolean::New(env, cnori::CloudRegistry::global().cancel_job(job_id));
}

Napi::Value ListClouds(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const auto list = cnori::CloudRegistry::global().list();
  Napi::Array arr = Napi::Array::New(env, list.size());
  for (size_t i = 0; i < list.size(); ++i) {
    arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, list[i]));
  }
  return arr;
}

Napi::Value RemoveCloud(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return Napi::Boolean::New(env, false);
  return Napi::Boolean::New(env, cnori::CloudRegistry::global().remove(info[0].As<Napi::Number>().Uint32Value()));
}

/// H-28: restoreCloudVersion(cloudId, version) -> CloudSummary of the new head. Undo / redo of a
/// native edit: an O(1) move of the head pointer to a retained version (no point data touched).
Napi::Value RestoreCloudVersion(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, version)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t id = info[0].As<Napi::Number>().Uint32Value();
  const double vnum = info[1].As<Napi::Number>().DoubleValue();
  if (!(vnum >= 1.0) || vnum > 9007199254740991.0 || vnum != static_cast<double>(static_cast<uint64_t>(vnum))) {
    Napi::TypeError::New(env, "version must be a positive integer").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto& reg = cnori::CloudRegistry::global();
  switch (reg.restore_version(id, static_cast<uint64_t>(vnum))) {
    case cnori::RestoreStatus::Restored: return cloud_summary_to_js(env, reg.summarize(id));
    case cnori::RestoreStatus::NotFound:
      Napi::Error::New(env, "Cloud ID not found").ThrowAsJavaScriptException();
      return env.Null();
    case cnori::RestoreStatus::NotRetained: break;
  }
  Napi::Error::New(env,
                   "This step's point data is no longer in memory: it was released to stay within the RAM "
                   "budget (raise it in Settings to keep more undo steps).")
      .ThrowAsJavaScriptException();
  return env.Null();
}

/// H-28: releaseCloudVersions(cloudId, versions[]) -> number released (versions no undo step needs).
Napi::Value ReleaseCloudVersions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsArray()) return Napi::Number::New(env, 0);
  const auto arr = info[1].As<Napi::Array>();
  std::vector<uint64_t> versions;
  versions.reserve(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    const Napi::Value v = arr.Get(i);
    if (!v.IsNumber()) continue;
    const double d = v.As<Napi::Number>().DoubleValue();
    if (d >= 1.0 && d <= 9007199254740991.0) versions.push_back(static_cast<uint64_t>(d));
  }
  const size_t n = cnori::CloudRegistry::global().release_versions(info[0].As<Napi::Number>().Uint32Value(), versions);
  return Napi::Number::New(env, static_cast<double>(n));
}

/// Packs centered, normalized [x, y, z, r, g, b] preview points directly into a V8 ArrayBuffer
/// (so even 10M-point clouds preview instantly in Phase 1 before Phase 2's full out-of-core octree!).
Napi::Value GetCloudPreviewBuffer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return rejected(env, "Expected cloudId");
  const uint32_t id = info[0].As<Napi::Number>().Uint32Value();
  const size_t max_pts = (info.Length() >= 2 && info[1].IsNumber())
      ? static_cast<size_t>(std::clamp<int64_t>(info[1].As<Napi::Number>().Int64Value(), 1, 2'000'000))
      : 500'000;

  auto cloud = cnori::CloudRegistry::global().get(id);
  if (!cloud || cloud->empty()) return rejected(env, "Cloud not found or empty");

  const size_t total = cloud->size();
  const size_t stride = std::max<size_t>(1, (total + max_pts - 1) / max_pts);
  const size_t out_pts = (total + stride - 1) / stride;
  const size_t float_count = out_pts * 6;
  Napi::ArrayBuffer ab = Napi::ArrayBuffer::New(env, float_count * sizeof(float));
  float* dst = static_cast<float*>(ab.Data());
  BufRef ref = persist_buffer(ab);

  return queue_lambda<int>(
      env, "cnori_preview",
      [cloud, dst, total, stride]() -> int {
        const auto& b = cloud->bounds;
        const float cx = 0.5f * (b.min_x + b.max_x);
        const float cy = 0.5f * (b.min_y + b.max_y);
        const float cz = 0.5f * (b.min_z + b.max_z);
        const float max_ext = std::max({b.max_x - b.min_x, b.max_y - b.min_y, b.max_z - b.min_z, 1e-4f});
        const float norm_scale = 2.0f / max_ext;

        float int_min = 0.0f, int_max = 1.0f;
        const bool has_rgb = cloud->has_rgb();
        const bool has_int = cloud->has_intensity();
        if (!has_rgb && has_int) {
          const auto mm = cnori::compute_minmax_f32(cloud->intensity.data(), total);
          if (mm.valid && mm.max_val > mm.min_val) {
            int_min = mm.min_val;
            int_max = mm.max_val;
          }
        }
        const float inv_int = 1.0f / std::max(int_max - int_min, 1e-6f);
        const float inv_z = 1.0f / std::max(b.max_z - b.min_z, 1e-6f);

        const float* px = cloud->x.data();
        const float* py = cloud->y.data();
        const float* pz = cloud->z.data();
        const uint8_t* pr = has_rgb ? cloud->r.data() : nullptr;
        const uint8_t* pg = has_rgb ? cloud->g.data() : nullptr;
        const uint8_t* pb = has_rgb ? cloud->b.data() : nullptr;
        const float* pi = has_int ? cloud->intensity.data() : nullptr;

        size_t k = 0;
        for (size_t i = 0; i < total; i += stride, ++k) {
          // Map Z-up geospatial/TLS coordinates to the Y-up preview viewport (x, z, -y)
          dst[k * 6 + 0] = (px[i] - cx) * norm_scale;
          dst[k * 6 + 1] = (pz[i] - cz) * norm_scale;
          dst[k * 6 + 2] = -(py[i] - cy) * norm_scale;
          if (has_rgb) {
            dst[k * 6 + 3] = static_cast<float>(pr[i]) * (1.0f / 255.0f);
            dst[k * 6 + 4] = static_cast<float>(pg[i]) * (1.0f / 255.0f);
            dst[k * 6 + 5] = static_cast<float>(pb[i]) * (1.0f / 255.0f);
          } else {
            const float t = std::clamp(
                has_int ? ((pi[i] - int_min) * inv_int) : ((pz[i] - b.min_z) * inv_z), 0.0f, 1.0f);
            dst[k * 6 + 3] = std::clamp(std::min(4.0f * t - 1.5f, -4.0f * t + 4.5f), 0.0f, 1.0f);
            dst[k * 6 + 4] = std::clamp(std::min(4.0f * t - 0.5f, -4.0f * t + 3.5f), 0.0f, 1.0f);
            dst[k * 6 + 5] = std::clamp(std::min(4.0f * t + 0.5f, -4.0f * t + 2.5f), 0.0f, 1.0f);
          }
        }
        return 0;
      },
      [ref, float_count, out_pts, total](Napi::Env e, int&) -> Napi::Value {
        Napi::Object out = Napi::Object::New(e);
        out.Set("xyzRgb", Napi::Float32Array::New(e, float_count, ref->Value(), 0));
        out.Set("pointCount", Napi::Number::New(e, static_cast<double>(out_pts)));
        out.Set("totalPoints", Napi::Number::New(e, static_cast<double>(total)));
        return out;
      });
}

Napi::Value GetCloudLabels(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return Napi::Array::New(env, 0);
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  if (!cloud || !cloud->has_labels()) return Napi::Array::New(env, 0);

  const size_t n = cloud->size();
  Napi::Array arr = Napi::Array::New(env, n);
  for (size_t i = 0; i < n; ++i) {
    Napi::Object item = Napi::Object::New(env);
    item.Set("label", Napi::String::New(env, cloud->point_labels[i]));
    item.Set("x", Napi::Number::New(env, static_cast<double>(cloud->x[i]) + cloud->global_shift[0]));
    item.Set("y", Napi::Number::New(env, static_cast<double>(cloud->y[i]) + cloud->global_shift[1]));
    item.Set("z", Napi::Number::New(env, static_cast<double>(cloud->z[i]) + cloud->global_shift[2]));
    arr.Set(static_cast<uint32_t>(i), item);
  }
  return arr;
}

Napi::Object octree_meta_to_js(Napi::Env env, uint32_t octree_id, const cnori::OctreeIndex& tree) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("octreeId", Napi::Number::New(env, octree_id));
  o.Set("name", Napi::String::New(env, tree.name));
  o.Set("sourcePath", Napi::String::New(env, tree.source_path));
  o.Set("totalPoints", Napi::Number::New(env, static_cast<double>(tree.total_points)));
  o.Set("nodeCount", Napi::Number::New(env, static_cast<double>(tree.nodes.size())));
  o.Set("maxDepth", Napi::Number::New(env, tree.max_depth));
  o.Set("payloadBytes", Napi::Number::New(env, static_cast<double>(tree.payload_byte_size())));
  o.Set("localBounds", aabb3f_to_js(env, tree.local_bounds));
  o.Set("rootSize", Napi::Number::New(env, tree.root_size));
  o.Set("scalarMin", Napi::Number::New(env, tree.scalar_min));
  o.Set("scalarMax", Napi::Number::New(env, tree.scalar_max));
  o.Set("hasRgb", Napi::Boolean::New(env, tree.has_rgb));
  o.Set("hasIntensity", Napi::Boolean::New(env, tree.has_intensity));
  o.Set("scalarName", Napi::String::New(env, tree.scalar_name()));
  o.Set("isMmapBacked", Napi::Boolean::New(env, tree.is_mmap_backed));

  Napi::Array shift = Napi::Array::New(env, 3);
  shift.Set(0u, Napi::Number::New(env, tree.global_shift[0]));
  shift.Set(1u, Napi::Number::New(env, tree.global_shift[1]));
  shift.Set(2u, Napi::Number::New(env, tree.global_shift[2]));
  o.Set("globalShift", shift);

  // Pack compact node hierarchy array for fast JS LOD traversal (zero payload points transferred here!)
  const size_t nc = tree.nodes.size();
  Napi::Array nodes_arr = Napi::Array::New(env, nc);
  for (size_t i = 0; i < nc; ++i) {
    const auto& n = tree.nodes[i];
    Napi::Object no = Napi::Object::New(env);
    no.Set("id", Napi::Number::New(env, n.node_id));
    no.Set("parentId", Napi::Number::New(env, n.parent_id));
    no.Set("firstChild", Napi::Number::New(env, n.first_child_index));
    no.Set("childCount", Napi::Number::New(env, n.child_count));
    no.Set("level", Napi::Number::New(env, n.level));
    no.Set("pointCount", Napi::Number::New(env, n.point_count));
    no.Set("subtreePoints", Napi::Number::New(env, n.subtree_points));
    no.Set("cx", Napi::Number::New(env, n.center[0]));
    no.Set("cy", Napi::Number::New(env, n.center[1]));
    no.Set("cz", Napi::Number::New(env, n.center[2]));
    no.Set("radius", Napi::Number::New(env, n.radius));
    no.Set("spacing", Napi::Number::New(env, n.spacing));
    nodes_arr.Set(static_cast<uint32_t>(i), no);
  }
  o.Set("nodes", nodes_arr);
  return o;
}

class BuildOctreeWorker : public Napi::AsyncWorker {
public:
  BuildOctreeWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      cnori::OctreeBuildOptions opts,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        opts_(opts),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    result_ = cnori::build_morton_octree(*cloud_, opts_, token_.get(), &reporter);
    if (result_.ok && !result_.octree) result_.ok = false;
    if (stop_before_commit(result_, token_)) return;
    octree_id_ = cnori::CloudRegistry::global().add_octree(result_.octree);
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!result_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(result_, "Octree build")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("meta", octree_meta_to_js(env, octree_id_, *result_.octree));
    out.Set("elapsedMs", Napi::Number::New(env, result_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  cnori::OctreeBuildOptions opts_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::OctreeBuildResult result_;
  uint32_t octree_id_ = 0;
};

/// BL-076: v2 opens whose node data is still unverified, by octree id. The octree is registered
/// (it checks each node on first read), the cloud is not: `finishCnoriOpenAsync` verifies the rest
/// and only then registers it, so no operator or export ever sees an unverified byte.
/// `removeOctree` drops the entry, so an entity removed before the finish leaks nothing.
class PendingCnoriOpens {
public:
  static PendingCnoriOpens& global() {
    static PendingCnoriOpens p;
    return p;
  }
  void put(uint32_t octree_id, cnori::CnoriOpenResult&& r) {
    std::lock_guard<std::mutex> lk(mu_);
    map_[octree_id] = std::make_shared<cnori::CnoriOpenResult>(std::move(r));
  }
  std::shared_ptr<cnori::CnoriOpenResult> take(uint32_t octree_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(octree_id);
    if (it == map_.end()) return nullptr;
    auto r = std::move(it->second);
    map_.erase(it);
    return r;
  }
  bool drop(uint32_t octree_id) { return take(octree_id) != nullptr; }
  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
  }

private:
  mutable std::mutex mu_;
  std::unordered_map<uint32_t, std::shared_ptr<cnori::CnoriOpenResult>> map_;
};

class OpenCnoriWorker : public JobWorker {
public:
  OpenCnoriWorker(Napi::Env env, std::string path, bool defer_verify, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), path_(std::move(path)), defer_(defer_verify) {}

  void Execute() override {
    // H-27: a v2 file opens as a full, editable cloud (every attribute) plus an octree over it,
    // with no rebuild; a v1 file opens view-only from its memory-mapped render payload, as before.
    // BL-076: with `deferVerify`, a v2 open returns its octree before the node data is verified;
    // the cloud follows from `finishCnoriOpenAsync`.
    auto reporter = job_reporter(job_id_);
    reporter.report(0.0f, "Opening .cnori");
    cnori::CnoriOpenOptions opts;
    opts.defer_node_checks = defer_;
    result_ = cnori::open_cnori(path_, token_.get(), &reporter, opts);
    if (result_.ok && !result_.octree) {
      result_.ok = false;
      result_.error = "Failed to open .cnori";
    }
    if (stop_before_commit(result_, token_)) return;
    octree_id_ = cnori::CloudRegistry::global().add_octree(result_.octree);
    if (result_.verifier) {
      pending_ = true;
      tree_ = result_.octree;
      const double open_ms = result_.elapsed_ms;  // the response reports the open (review F-02)
      PendingCnoriOpens::global().put(octree_id_, std::move(result_));
      result_ = cnori::CnoriOpenResult{};
      result_.ok = true;
      result_.format_version = 2;
      result_.octree = tree_;
      result_.elapsed_ms = open_ms;
      return;
    }
    if (result_.has_cloud) {
      cloud_id_ = cnori::CloudRegistry::global().add(std::move(result_.cloud));
      summary_ = cnori::CloudRegistry::global().summarize(cloud_id_);
    }
  }

  void Resolve(Napi::Env env) override {
    if (!result_.ok) return reject(env, failure_message(result_, "Opening .cnori"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("meta", octree_meta_to_js(env, octree_id_, *result_.octree));
    out.Set("elapsedMs", Napi::Number::New(env, result_.elapsed_ms));
    out.Set("formatVersion", Napi::Number::New(env, result_.format_version));
    if (cloud_id_ != 0) out.Set("cloud", cloud_summary_to_js(env, summary_));
    if (pending_) out.Set("pendingVerify", Napi::Boolean::New(env, true));
    deferred_.Resolve(out);
  }

private:
  std::string path_;
  bool defer_ = false;
  bool pending_ = false;
  std::shared_ptr<cnori::OctreeIndex> tree_;
  cnori::CnoriOpenResult result_;
  uint32_t octree_id_ = 0;
  uint32_t cloud_id_ = 0;
  cnori::CloudSummary summary_;
};

/// BL-076: verifies the rest of a deferred open and registers its cloud.
class FinishCnoriOpenWorker : public JobWorker {
public:
  FinishCnoriOpenWorker(Napi::Env env, std::shared_ptr<cnori::CnoriOpenResult> pending, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), pending_(std::move(pending)) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    pending_->elapsed_ms = 0.0;  // elapsedMs is the verification alone; the open reported its own
    result_ = cnori::finish_cnori_open(std::move(*pending_), token_.get(), &reporter);
    pending_.reset();
    if (stop_before_commit(result_, token_)) return;
    cloud_id_ = cnori::CloudRegistry::global().add(std::move(result_.cloud));
    summary_ = cnori::CloudRegistry::global().summarize(cloud_id_);
  }

  void Resolve(Napi::Env env) override {
    if (!result_.ok) return reject(env, failure_message(result_, "Verifying .cnori"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    out.Set("elapsedMs", Napi::Number::New(env, result_.elapsed_ms));
    deferred_.Resolve(out);
  }

private:
  std::shared_ptr<cnori::CnoriOpenResult> pending_;
  cnori::CnoriOpenResult result_;
  uint32_t cloud_id_ = 0;
  cnori::CloudSummary summary_;
};

class SaveCnoriWorker : public JobWorker {
public:
  SaveCnoriWorker(Napi::Env env, cnori::OctreePtr octree, cnori::CloudVersionPtr cloud, std::string path,
                  Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), octree_(std::move(octree)), cloud_(std::move(cloud)), path_(std::move(path)) {}

  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    // H-27: always writes `.cnori` v2. With a cloud: every attribute of its head version, in the
    // octree's node order when the octree still indexes those positions (else a fresh order).
    // Without one (a view-only v1 file): the v1 payload converted to columns.
    res_ = run_write(token_, &reporter, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      if (cloud_) return cnori::save_cnori(*cloud_, octree_.get(), path_, err, c, r);
      if (!octree_ || !octree_->is_mmap_backed) {
        if (err) *err = "Saving .cnori needs the cloud of this octree";
        return false;
      }
      cnori::V1Conversion conv = cnori::cloud_from_v1_octree(*octree_);
      if (!conv.ok) {
        if (err) *err = conv.error;
        return false;
      }
      return cnori::save_cnori(conv.cloud, conv.octree.get(), path_, err, c, r);
    });
    if (res_.ok) {
      std::error_code ec;
      file_bytes_ = static_cast<double>(std::filesystem::file_size(cnori::utf8_path(path_), ec));
    }
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }

  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Saving .cnori"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("ok", Napi::Boolean::New(env, true));
    out.Set("fileBytes", Napi::Number::New(env, file_bytes_));
    out.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(out);
  }

private:
  cnori::OctreePtr octree_;
  cnori::CloudVersionPtr cloud_;
  std::string path_;
  WriteOutcome res_;
  double file_bytes_ = 0.0;
  double elapsed_ms_ = 0.0;
};

Napi::Value BuildOctreeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected cloudId").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  cnori::OctreeBuildOptions opts{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("maxNodePoints")) opts.max_node_points = o.Get("maxNodePoints").ToNumber().Uint32Value();
    if (o.Has("internalLodPoints")) opts.internal_lod_points = o.Get("internalLodPoints").ToNumber().Uint32Value();
    if (o.Has("maxDepth")) opts.max_depth = o.Get("maxDepth").ToNumber().Uint32Value();
    if (o.Has("scalarField") && o.Get("scalarField").IsString()) {
      opts.scalar_field = o.Get("scalarField").As<Napi::String>().Utf8Value();
    }
  }

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    Napi::Object handle = Napi::Object::New(env);
    handle.Set("jobId", Napi::Number::New(env, 0));
    handle.Set("promise", deferred.Promise());
    return handle;
  }

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new BuildOctreeWorker(env, std::move(cloud), opts, job_id, std::move(token), deferred);
  worker->Queue();

  Napi::Object handle = Napi::Object::New(env);
  handle.Set("jobId", Napi::Number::New(env, job_id));
  handle.Set("promise", deferred.Promise());
  return handle;
}

Napi::Value OpenCnoriCacheAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath string").ThrowAsJavaScriptException();
    return env.Null();
  }
  bool defer_verify = false;
  if (info.Length() >= 2 && info[1].IsObject()) {
    const Napi::Value d = info[1].As<Napi::Object>().Get("deferVerify");
    defer_verify = d.IsBoolean() && d.As<Napi::Boolean>().Value();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new OpenCnoriWorker(env, info[0].As<Napi::String>().Utf8Value(), defer_verify, deferred);
  worker->Queue();
  return deferred.Promise();
}

/// BL-076: finishCnoriOpenAsync(octreeId) -> { cloud, elapsedMs }. Verifies the node data of an
/// open made with `deferVerify` and registers its cloud. Rejects on a checksum mismatch (the
/// octree keeps hiding the damaged nodes), on cancel, and for an octree with no pending open.
Napi::Value FinishCnoriOpenAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected octreeId").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto pending = PendingCnoriOpens::global().take(info[0].As<Napi::Number>().Uint32Value());
  if (!pending) return rejected(env, "No .cnori open is waiting for verification on this octree");
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new FinishCnoriOpenWorker(env, std::move(pending), deferred);
  worker->Queue();
  return deferred.Promise();
}

/// H-27b3: probePointFileAsync(path, loadOptions?) -> { streamable, scanRecords, scanRowBytes,
/// estimatedBytes, ramBudgetBytes }. Headers only; the UI uses it to choose load or ingest.
Napi::Value ProbePointFileAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath string").ThrowAsJavaScriptException();
    return env.Null();
  }
  std::string path = info[0].As<Napi::String>().Utf8Value();
  const cnori::LoadOptions opts = load_options_from(info, 1);
  struct Out {
    cnori::PointFileProbe probe;
    size_t budget = 0;
  };
  return queue_lambda<Out>(
      env, "cnori_probe_point_file",
      [path, opts]() {
        Out o;
        o.probe = cnori::probe_point_file(path, opts);
        o.budget = cnori::CacheBudget::global().limit();
        if (!o.probe.ok) throw std::runtime_error(o.probe.error);
        return o;
      },
      [](Napi::Env e, Out& o) -> Napi::Value {
        Napi::Object out = Napi::Object::New(e);
        const auto& p = o.probe;
        out.Set("streamable", Napi::Boolean::New(e, p.streamable));
        Napi::Array recs = Napi::Array::New(e, p.scan_records.size());
        Napi::Array rows = Napi::Array::New(e, p.scan_row_bytes.size());
        for (size_t i = 0; i < p.scan_records.size(); ++i) {
          recs.Set(static_cast<uint32_t>(i), Napi::Number::New(e, static_cast<double>(p.scan_records[i])));
          rows.Set(static_cast<uint32_t>(i), Napi::Number::New(e, p.scan_row_bytes[i]));
        }
        out.Set("scanRecords", recs);
        out.Set("scanRowBytes", rows);
        out.Set("estimatedBytes", Napi::Number::New(e, static_cast<double>(p.estimated_bytes)));
        out.Set("ramBudgetBytes", Napi::Number::New(e, static_cast<double>(o.budget)));
        return out;
      });
}

/// H-27b3: ingests every scan of a point file into `.cnori` v2 under the RAM budget (H-27b2), then
/// opens each result mapped (H-27c), exactly like opening a `.cnori` file. The output file's name
/// is removed as soon as it is open: the mapping keeps its data, and the OS frees the disk space
/// when the last version of the cloud lets go of it. So releasing the entity deletes the cache.
class IngestToCnoriWorker : public JobWorker {
public:
  IngestToCnoriWorker(Napi::Env env, std::string in_path, std::string out_base, cnori::LoadOptions opts,
                      Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), in_(std::move(in_path)), out_base_(std::move(out_base)), opts_(opts) {}

  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    auto rd = cnori::open_point_batch_reader(in_, opts_, &error_);
    if (!rd) return;
    const size_t n = rd->scan_count();
    for (size_t s = 0; s < n; ++s) {
      if (token_ && token_->is_cancelled()) {
        cancelled_ = true;
        return;
      }
      const float a = static_cast<float>(s) / static_cast<float>(n);
      const float b = static_cast<float>(s + 1) / static_cast<float>(n);
      const std::string out = out_base_ + "-" + std::to_string(s) + ".cnori";
      auto ingest_rep = cnori::sub_progress(&reporter, a, a + 0.95f * (b - a));
      const cnori::CnoriIngestResult ing = cnori::ingest_cnori(*rd, s, out, {}, token_.get(), &ingest_rep);
      if (!ing.ok) {
        if (ing.empty_input && !ing.cancelled) continue;  // a scan with no valid point adds no entity
        cancelled_ = ing.cancelled;
        error_ = ing.error;
        return;
      }
      auto open_rep = cnori::sub_progress(&reporter, a + 0.95f * (b - a), b);
      Scan sc;
      sc.stats = ing.stats;
      sc.open = cnori::open_cnori(out, token_.get(), &open_rep);
      std::error_code ec;
      std::filesystem::remove(cnori::utf8_path(out), ec);
      sc.unlinked = !ec;
      if (sc.open.cancelled || (token_ && token_->is_cancelled())) {
        cancelled_ = true;
        return;
      }
      if (!sc.open.ok || !sc.open.has_cloud || !sc.open.octree) {
        error_ = sc.open.error.empty() ? "Opening the ingested .cnori failed" : sc.open.error;
        return;
      }
      sc.open.cloud.source_path = in_;
      sc.open.octree->source_path = in_;
      // The cache file's name is ours, not the user's: show the scan's own name, as loadCloud does.
      const std::string& scan_name = rd->prototype(s).name;
      if (!scan_name.empty()) {
        sc.open.cloud.name = scan_name;
        sc.open.octree->name = scan_name;
      }
      sc.ingest_ms = ing.elapsed_ms;
      scans_.push_back(std::move(sc));
    }
    if (scans_.empty()) {
      error_ = "The file holds no valid point";
      return;
    }
    // Registered only when every scan made it, so a failure leaves nothing behind.
    auto& reg = cnori::CloudRegistry::global();
    for (Scan& sc : scans_) {
      sc.cloud_id = reg.add(std::move(sc.open.cloud));
      sc.summary = reg.summarize(sc.cloud_id);
      sc.octree_id = reg.add_octree(sc.open.octree);
    }
    ok_ = true;
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }

  void Resolve(Napi::Env env) override {
    if (!ok_) {
      if (cancelled_) return reject(env, cancelled_message("Ingesting the file"));
      return reject(env, error_.empty() ? std::string("Ingesting the file failed") : error_);
    }
    Napi::Array arr = Napi::Array::New(env, scans_.size());
    for (size_t i = 0; i < scans_.size(); ++i) {
      const Scan& sc = scans_[i];
      Napi::Object o = Napi::Object::New(env);
      o.Set("meta", octree_meta_to_js(env, sc.octree_id, *sc.open.octree));
      o.Set("cloud", cloud_summary_to_js(env, sc.summary));
      o.Set("cacheUnlinked", Napi::Boolean::New(env, sc.unlinked));
      Napi::Object st = Napi::Object::New(env);
      st.Set("points", Napi::Number::New(env, static_cast<double>(sc.stats.points)));
      st.Set("buckets", Napi::Number::New(env, sc.stats.buckets));
      st.Set("spillBytes", Napi::Number::New(env, static_cast<double>(sc.stats.spill_bytes)));
      st.Set("overBudget", Napi::Boolean::New(env, sc.stats.over_budget));
      st.Set("elapsedMs", Napi::Number::New(env, sc.ingest_ms));
      st.Set("openElapsedMs", Napi::Number::New(env, sc.open.elapsed_ms));
      o.Set("ingest", st);
      arr.Set(static_cast<uint32_t>(i), o);
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("scans", arr);
    out.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(out);
  }

private:
  struct Scan {
    cnori::CnoriIngestStats stats;
    cnori::CnoriOpenResult open;
    bool unlinked = false;
    double ingest_ms = 0.0;
    uint32_t cloud_id = 0;
    uint32_t octree_id = 0;
    cnori::CloudSummary summary;
  };
  std::string in_;
  std::string out_base_;
  cnori::LoadOptions opts_;
  std::vector<Scan> scans_;
  std::string error_;
  bool ok_ = false;
  bool cancelled_ = false;
  double elapsed_ms_ = 0.0;
};

/// ingestCloudToCnoriAsync(inPath, outBase, loadOptions?) -> Promise<{ scans, elapsedMs }>.
/// Writes `${outBase}-${scan}.cnori` (removed again once open); job-bound (cancel + progress).
Napi::Value IngestCloudToCnoriAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Expected (inPath, outBase)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new IngestToCnoriWorker(env, info[0].As<Napi::String>().Utf8Value(),
                                         info[1].As<Napi::String>().Utf8Value(), load_options_from(info, 2), deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value SaveCnoriCacheAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Expected (octreeId, filePath, cloudId?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto octree = cnori::CloudRegistry::global().get_octree(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!octree) {
    deferred.Reject(Napi::Error::New(env, "Octree ID not found").Value());
    return deferred.Promise();
  }
  // H-27: the cloud's head version is snapshotted now; edits committed while saving go to the
  // next save.
  cnori::CloudVersionPtr cloud;
  if (info.Length() >= 3 && info[2].IsNumber()) {
    cloud = cnori::CloudRegistry::global().get(info[2].As<Napi::Number>().Uint32Value());
    if (!cloud) {
      deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
      return deferred.Promise();
    }
  }
  auto* worker = new SaveCnoriWorker(env, std::move(octree), std::move(cloud), info[1].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

/// removeRaster(rasterId): releases a Rasterize / 2.5D Volume grid (H-07: it used to be unreachable).
Napi::Value RemoveRaster(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return Napi::Boolean::New(env, false);
  return Napi::Boolean::New(env, cnori::CloudRegistry::global().remove_raster(info[0].As<Napi::Number>().Uint32Value()));
}

Napi::Value RemoveOctree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return Napi::Boolean::New(env, false);
  const uint32_t octree_id = info[0].As<Napi::Number>().Uint32Value();
  PendingCnoriOpens::global().drop(octree_id);  // BL-076: its unverified cloud goes with it
  return Napi::Boolean::New(env, cnori::CloudRegistry::global().remove_octree(octree_id));
}

/// Fetches a batch of octree tiles as quantized 16 B/pt GPU tiles (H-22, gpu_tile.hpp) from RAM or mmap .cnori
/// into a single V8-sandbox-safe ArrayBuffer (minimizing Electron IPC calls per frame).
Napi::Value FetchOctreeTilesBatch(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber()) return rejected(env, "Expected (octreeId, nodeIdsArray)");

  const uint32_t octree_id = info[0].As<Napi::Number>().Uint32Value();
  auto tree = cnori::CloudRegistry::global().get_octree(octree_id);
  if (!tree) return rejected(env, "Octree ID not found");

  std::vector<uint32_t> node_ids;
  if (info[1].IsTypedArray()) {
    if (info[1].As<Napi::TypedArray>().TypedArrayType() != napi_uint32_array) {
      return rejected(env, "Expected Uint32Array or Array of nodeIds");
    }
    auto ta = info[1].As<Napi::Uint32Array>();
    node_ids.assign(ta.Data(), ta.Data() + ta.ElementLength());
  } else if (info[1].IsArray()) {
    auto arr = info[1].As<Napi::Array>();
    node_ids.reserve(arr.Length());
    for (uint32_t i = 0; i < arr.Length(); ++i) node_ids.push_back(arr.Get(i).ToNumber().Uint32Value());
  } else {
    return rejected(env, "Expected Uint32Array or Array of nodeIds");
  }

  // Sizing pass on the JS thread reads node metadata only; the payload copy (which may
  // page-fault an mmap-backed .cnori) runs on a worker thread.
  // Offsets are uint32 on the wire, and one message should stay far below that anyway.
  constexpr size_t kMaxTileBatchBytes = size_t{1} << 30;  // 1 GiB
  const size_t k = node_ids.size();
  size_t total_bytes = 0;
  for (const uint32_t nid : node_ids) {
    total_bytes += static_cast<size_t>(tree->node_point_count(nid)) * cnori::kGpuTileBytesPerPoint;
    if (total_bytes > kMaxTileBatchBytes) return rejected(env, "Tile batch exceeds 1 GiB; request fewer nodes per batch");
  }
  total_bytes = 0;
  Napi::ArrayBuffer off_ab = Napi::ArrayBuffer::New(env, k * sizeof(uint32_t));
  Napi::ArrayBuffer cnt_ab = Napi::ArrayBuffer::New(env, k * sizeof(uint32_t));
  Napi::ArrayBuffer quant_ab = Napi::ArrayBuffer::New(env, k * cnori::kGpuTileQuantFloats * sizeof(float));
  std::memset(quant_ab.Data(), 0, quant_ab.ByteLength());
  auto* quant = static_cast<float*>(quant_ab.Data());
  auto* offsets = static_cast<uint32_t*>(off_ab.Data());
  auto* counts = static_cast<uint32_t*>(cnt_ab.Data());
  for (size_t i = 0; i < k; ++i) {
    const uint32_t cnt = tree->node_point_count(node_ids[i]);
    counts[i] = 0;
    offsets[i] = 0;
    if (cnt > 0) {
      counts[i] = cnt;
      offsets[i] = static_cast<uint32_t>(total_bytes);
      total_bytes += static_cast<size_t>(cnt) * cnori::kGpuTileBytesPerPoint;
    }
  }
  Napi::ArrayBuffer payload_ab = Napi::ArrayBuffer::New(env, total_bytes);
  uint8_t* dst = static_cast<uint8_t*>(payload_ab.Data());
  std::vector<uint32_t> counts_copy(counts, counts + k);
  std::vector<uint32_t> offsets_copy(offsets, offsets + k);
  BufRef payload_ref = persist_buffer(payload_ab);
  BufRef off_ref = persist_buffer(off_ab);
  BufRef cnt_ref = persist_buffer(cnt_ab);
  BufRef quant_ref = persist_buffer(quant_ab);

  return queue_lambda<int>(
      env, "cnori_fetch_tiles",
      [tree, dst, quant, counts, node_ids = std::move(node_ids), counts_copy, offsets_copy]() -> int {
        // H-22: each node is packed as a quantized 16 B/pt GPU tile (gpu_tile.hpp) straight into
        // the JS ArrayBuffer, in parallel over the batch's nodes. Source points: the mmap payload
        // (no copy) or the in-memory octree's tile cache / column gather (H-08 / H-09).
        // Offsets are multiples of 16, so 4-byte aligned.
        cnori::ThreadPool::global().parallel_for(node_ids.size(), 1, [&](size_t b, size_t e, uint32_t) {
          std::vector<cnori::GpuPoint20> scratch;
          for (size_t i = b; i < e; ++i) {
            const uint32_t cnt = counts_copy[i];
            if (cnt == 0) continue;
            // A node that cannot be read (changed, or BL-076: failed its checksum) is sent as
            // empty, never as `cnt` zeroed points. `counts` is not visible to JS until resolve.
            const auto unreadable = [&] { counts[i] = 0; };
            if (tree->node_point_count(node_ids[i]) != cnt) {
              unreadable();
              continue;
            }
            const cnori::GpuPoint20* src = nullptr;
            if (tree->is_mmap_backed) {
              uint32_t got = 0;
              src = tree->node_points(node_ids[i], got, scratch);
              if (got != cnt) {
                unreadable();
                continue;
              }
            } else {
              scratch.resize(cnt);
              if (tree->copy_node_points(node_ids[i], scratch.data(), /*use_cache=*/true) != cnt) {
                unreadable();
                continue;
              }
              src = scratch.data();
            }
            cnori::pack_gpu_tile(src, cnt, dst + offsets_copy[i], quant + i * cnori::kGpuTileQuantFloats);
          }
        });
        cnori::CacheBudget::global().enforce();  // H-09: new tiles count against the RAM budget
        return 0;
      },
      [payload_ref, off_ref, cnt_ref, quant_ref, total_bytes, k](Napi::Env e, int&) -> Napi::Value {
        Napi::Object out = Napi::Object::New(e);
        out.Set("payload", Napi::Uint8Array::New(e, total_bytes, payload_ref->Value(), 0));
        out.Set("byteOffsets", Napi::Uint32Array::New(e, k, off_ref->Value(), 0));
        out.Set("pointCounts", Napi::Uint32Array::New(e, k, cnt_ref->Value(), 0));
        out.Set("quant", Napi::Float32Array::New(e, k * cnori::kGpuTileQuantFloats, quant_ref->Value(), 0));
        return out;
      });
}

// -----------------------------------------------------------------------------
// Phase 3 Native Operations: Histogram + Otsu, Scalar Filter/Split, Clone, Merge, Transform
// -----------------------------------------------------------------------------

Napi::Value ComputeScalarHistogram(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return rejected(env, "Expected cloudId");
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  std::string field = (info.Length() >= 2 && info[1].IsString()) ? info[1].As<Napi::String>().Utf8Value() : "Intensity";
  const uint32_t bins = (info.Length() >= 3 && info[2].IsNumber()) ? info[2].As<Napi::Number>().Uint32Value() : 128;

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  if (!cloud) return rejected(env, "Cloud ID not found");

  return queue_lambda<cnori::ScalarHistogramResult>(
      env, "cnori_histogram",
      [cloud, field = std::move(field), bins]() { return cnori::compute_scalar_histogram(*cloud, field, bins); },
      [](Napi::Env e, cnori::ScalarHistogramResult& h) -> Napi::Value {
        Napi::Object out = Napi::Object::New(e);
        out.Set("valid", Napi::Boolean::New(e, h.valid));
        out.Set("fieldName", Napi::String::New(e, h.field_name));
        out.Set("min", Napi::Number::New(e, h.min_val));
        out.Set("max", Napi::Number::New(e, h.max_val));
        out.Set("mean", Napi::Number::New(e, h.mean));
        out.Set("stdDev", Napi::Number::New(e, h.std_dev));
        out.Set("otsuThreshold", Napi::Number::New(e, h.otsu_threshold));
        out.Set("totalCount", Napi::Number::New(e, static_cast<double>(h.total_count)));
        Napi::Array arr = Napi::Array::New(e, h.bins.size());
        for (size_t i = 0; i < h.bins.size(); ++i) arr.Set(static_cast<uint32_t>(i), Napi::Number::New(e, h.bins[i]));
        out.Set("bins", arr);
        return out;
      });
}

class FilterScalarWorker : public Napi::AsyncWorker {
public:
  FilterScalarWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      std::string field,
      float min_val,
      float max_val,
      bool split_outside,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        field_(std::move(field)),
        min_val_(min_val),
        max_val_(max_val),
        split_outside_(split_outside),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::filter_cloud_by_scalar(*cloud_, field_, min_val_, max_val_, split_outside_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      if (!res_.inside.empty()) {
        const uint32_t id_in = cnori::CloudRegistry::global().add(std::move(res_.inside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id_in));
      }
      if (res_.has_outside && !res_.outside.empty()) {
        const uint32_t id_out = cnori::CloudRegistry::global().add(std::move(res_.outside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id_out));
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Scalar filter")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    Napi::Array arr = Napi::Array::New(env, created_.size());
    for (size_t i = 0; i < created_.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, created_[i]));
    }
    out.Set("clouds", arr);
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  std::string field_;
  float min_val_;
  float max_val_;
  bool split_outside_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::ScalarFilterResult res_;
  std::vector<cnori::CloudSummary> created_;
};

Napi::Value FilterCloudByScalarAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 4 || !info[0].IsNumber() || !info[1].IsString() || !info[2].IsNumber() || !info[3].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, fieldName, minVal, maxVal, splitOutside?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  std::string field = info[1].As<Napi::String>().Utf8Value();
  const float min_val = info[2].As<Napi::Number>().FloatValue();
  const float max_val = info[3].As<Napi::Number>().FloatValue();
  const bool split = (info.Length() >= 5 && info[4].IsBoolean()) ? info[4].As<Napi::Boolean>().Value() : false;

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new FilterScalarWorker(
      env, std::move(cloud), std::move(field), min_val, max_val, split, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value CloneCloud(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return rejected(env, "Expected cloudId");
  auto src = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  if (!src) return rejected(env, "Cloud ID not found");
  std::string name = (info.Length() >= 2 && info[1].IsString()) ? info[1].As<Napi::String>().Utf8Value() : "";
  return queue_lambda<cnori::CloudSummary>(
      env, "cnori_clone",
      [src, name = std::move(name)]() {
        auto& reg = cnori::CloudRegistry::global();
        const uint32_t new_id = reg.add(cnori::clone_cloud(*src, name));
        return reg.summarize(new_id);
      },
      [](Napi::Env e, cnori::CloudSummary& sm) -> Napi::Value { return cloud_summary_to_js(e, sm); });
}

Napi::Value MergeClouds(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsArray()) return rejected(env, "Expected cloudIds array");
  Napi::Array ids = info[0].As<Napi::Array>();
  std::vector<cnori::CloudVersionPtr> list;
  std::vector<cnori::EntityTransform> placed;  // BL-086: per cloud, where the scene shows it
  const bool has_transforms = info.Length() >= 3 && info[2].IsArray();
  for (uint32_t i = 0; i < ids.Length(); ++i) {
    cnori::EntityTransform t;
    if (has_transforms && !parse_entity_transform(env, info[2].As<Napi::Array>().Get(i), t)) return env.Null();
    auto c = cnori::CloudRegistry::global().get(ids.Get(i).ToNumber().Uint32Value());
    if (!c) continue;
    list.push_back(std::move(c));
    placed.push_back(t);
  }
  if (list.empty()) return rejected(env, "No valid clouds to merge");
  std::string name = (info.Length() >= 2 && info[1].IsString()) ? info[1].As<Napi::String>().Utf8Value() : "Merged_Cloud";
  return queue_lambda<cnori::CloudSummary>(
      env, "cnori_merge",
      [list = std::move(list), placed = std::move(placed), name = std::move(name)]() mutable {
        auto& reg = cnori::CloudRegistry::global();
        for (size_t i = 0; i < list.size(); ++i) list[i] = cnori::placed_as_shown(std::move(list[i]), placed[i]);
        const uint32_t new_id = reg.add(cnori::merge_clouds(list, name));
        return reg.summarize(new_id);
      },
      [](Napi::Env e, cnori::CloudSummary& sm) -> Napi::Value { return cloud_summary_to_js(e, sm); });
}

Napi::Value ApplyTransformToCloud(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsArray()) {
    return rejected(env, "Expected (cloudId, mat16RowMajor)");
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  if (!cnori::CloudRegistry::global().get(cloud_id)) return rejected(env, "Cloud ID not found");
  Napi::Array arr = info[1].As<Napi::Array>();
  if (arr.Length() != 16) return rejected(env, "Expected 16-element row-major 4x4 matrix");
  std::array<double, 16> m{};
  for (uint32_t i = 0; i < 16; ++i) m[i] = arr.Get(i).ToNumber().DoubleValue();
  const bool apply_to_global =
      (info.Length() >= 3 && info[2].IsBoolean()) ? info[2].As<Napi::Boolean>().Value() : false;
  // BL-086: a cloud the scene shows elsewhere is moved from there; its transform ends up in the data.
  cnori::EntityTransform shown;
  if (!parse_entity_transform(info, 3, shown)) return env.Null();
  if (shown && !apply_to_global) return rejected(env, "An entity transform needs applyToGlobal");
  return queue_lambda<cnori::CloudSummary>(
      env, "cnori_transform_cloud",
      [cloud_id, m, apply_to_global, shown]() {
        // A transform is a delta, so on a conflict it is re-applied to the newer head (rebase)
        // instead of failing: two quick gizmo moves must both land.
        auto& reg = cnori::CloudRegistry::global();
        for (int attempt = 0; attempt < kTransformRebaseAttempts; ++attempt) {
          const auto base = reg.get(cloud_id);
          if (!base) throw std::runtime_error("The cloud was deleted while the operation was running.");
          cnori::PointCloud next = *base;  // shares columns; x/y/z (+normals) detach when written
          if (apply_to_global) {
            cnori::apply_global_transform_to_cloud(next, cnori::shown_global_matrix(shown, next.global_shift, m), true);
          } else {
            cnori::apply_transform_to_cloud(next, m.data());
          }
          // Summarize *this* result (the head may already be newer by the time we return).
          cnori::CloudSummary summary = cnori::CloudRegistry::summarize_cloud(cloud_id, next);
          const auto st = reg.commit(cloud_id, base, std::move(next), &summary.version);
          if (st == cnori::CommitStatus::Committed) return summary;
          if (st == cnori::CommitStatus::NotFound) throw std::runtime_error("The cloud was deleted while the operation was running.");
        }
        throw std::runtime_error(kCommitConflictMessage);
      },
      [](Napi::Env e, cnori::CloudSummary& sm) -> Napi::Value { return cloud_summary_to_js(e, sm); });
}

// -----------------------------------------------------------------------------
// Phase 4 Native Operations: Octree Ray Picking, Elevation Profile,
// Clipping Box, Repeat-Slice Contours, and SIMD Polygon / Brush Segmentation
// -----------------------------------------------------------------------------

std::array<double, 16> parse_mat16_or_identity(Napi::Value val) {
  std::array<double, 16> m = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0};
  if (val.IsArray()) {
    Napi::Array a = val.As<Napi::Array>();
    if (a.Length() == 16) {
      for (uint32_t i = 0; i < 16; ++i) m[i] = a.Get(i).ToNumber().DoubleValue();
    }
  } else if (val.IsTypedArray()) {
    Napi::TypedArray ta = val.As<Napi::TypedArray>();
    if (ta.TypedArrayType() == napi_float32_array) {
      auto fa = val.As<Napi::Float32Array>();
      if (fa.ElementLength() == 16) {
        for (size_t i = 0; i < 16; ++i) m[i] = static_cast<double>(fa[i]);
      }
    } else if (ta.TypedArrayType() == napi_float64_array) {
      auto da = val.As<Napi::Float64Array>();
      if (da.ElementLength() == 16) {
        for (size_t i = 0; i < 16; ++i) m[i] = da[i];
      }
    }
  }
  return m;
}

std::array<double, 3> parse_vec3(Napi::Value val, std::array<double, 3> def = {0.0, 0.0, 0.0}) {
  if (val.IsArray()) {
    Napi::Array a = val.As<Napi::Array>();
    if (a.Length() >= 3) {
      return {
          a.Get(0u).ToNumber().DoubleValue(),
          a.Get(1u).ToNumber().DoubleValue(),
          a.Get(2u).ToNumber().DoubleValue()};
    }
  }
  return def;
}

cnori::OrientedClipBox parse_clip_box(Napi::Object o) {
  cnori::OrientedClipBox box{};
  if (o.Has("invMatrix")) box.inv_matrix_row_major = parse_mat16_or_identity(o.Get("invMatrix"));
  if (o.Has("halfExtents")) box.half_extents = parse_vec3(o.Get("halfExtents"), {1.0, 1.0, 1.0});
  if (o.Has("invert")) box.invert = o.Get("invert").ToBoolean().Value();
  return box;
}

cnori::SegmentMode parse_segment_mode(const std::string& s) {
  if (s == "out" || s == "outside") return cnori::SegmentMode::KeepOutside;
  if (s == "split" || s == "both") return cnori::SegmentMode::SplitBoth;
  return cnori::SegmentMode::KeepInside;
}

Napi::Value PickPointOctree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[0].IsNumber() || !info[2].IsObject()) {
    return rejected(env, "Expected (octreeId, cloudIdOrNull, pickParams)");
  }
  const uint32_t octree_id = info[0].As<Napi::Number>().Uint32Value();
  auto tree = cnori::CloudRegistry::global().get_octree(octree_id);
  if (!tree) return rejected(env, "Octree ID not found");

  cnori::CloudVersionPtr cloud;
  if (info[1].IsNumber()) {
    cloud = cnori::CloudRegistry::global().get(info[1].As<Napi::Number>().Uint32Value());
  }

  Napi::Object p = info[2].As<Napi::Object>();
  cnori::RayPickRequest req{};
  if (p.Has("rayOrigin")) req.ray_origin = parse_vec3(p.Get("rayOrigin"));
  if (p.Has("rayDir")) req.ray_dir = parse_vec3(p.Get("rayDir"), {0.0, 0.0, -1.0});
  if (p.Has("coneTanHalfAngle")) req.cone_tan_half_angle = p.Get("coneTanHalfAngle").ToNumber().DoubleValue();
  if (p.Has("orthoRadius")) req.ortho_radius = p.Get("orthoRadius").ToNumber().DoubleValue();
  if (p.Has("minT")) req.min_t = p.Get("minT").ToNumber().DoubleValue();
  if (p.Has("maxT")) req.max_t = p.Get("maxT").ToNumber().DoubleValue();
  if (p.Has("hintDepthT") && p.Get("hintDepthT").IsNumber()) {
    req.hint_depth_t = p.Get("hintDepthT").ToNumber().DoubleValue();
  }
  if (p.Has("modelMatrix")) req.model_matrix_row_major = parse_mat16_or_identity(p.Get("modelMatrix"));
  if (p.Has("clipBox") && p.Get("clipBox").IsObject()) {
    req.use_clip_box = true;
    req.clip_box = parse_clip_box(p.Get("clipBox").As<Napi::Object>());
  }
  // BL-074: the scene frame's absolute origin, when the model matrix maps into the scene frame.
  if (p.Has("worldOrigin") && p.Get("worldOrigin").IsArray()) {
    req.world_origin = parse_vec3(p.Get("worldOrigin"));
  }

  return queue_lambda<cnori::RayPickHit>(
      env, "cnori_pick",
      [tree, cloud, req]() { return cnori::pick_point_octree(*tree, cloud.get(), req); },
      [](Napi::Env env, cnori::RayPickHit& hit) -> Napi::Value {
  Napi::Object out = Napi::Object::New(env);
  out.Set("hit", Napi::Boolean::New(env, hit.hit));
  out.Set("nodeId", Napi::Number::New(env, hit.node_id));
  out.Set("pointIndex", Napi::Number::New(env, hit.point_index));
  out.Set("hasCloudAttributes", Napi::Boolean::New(env, hit.has_cloud_attributes));

  auto make_arr3 = [&](double a, double b, double c) {
    Napi::Array arr = Napi::Array::New(env, 3);
    arr.Set(0u, Napi::Number::New(env, a));
    arr.Set(1u, Napi::Number::New(env, b));
    arr.Set(2u, Napi::Number::New(env, c));
    return arr;
  };
  out.Set("localXyz", make_arr3(hit.local_xyz[0], hit.local_xyz[1], hit.local_xyz[2]));
  out.Set("worldXyz", make_arr3(hit.world_xyz[0], hit.world_xyz[1], hit.world_xyz[2]));
  out.Set("globalXyz", make_arr3(hit.global_xyz[0], hit.global_xyz[1], hit.global_xyz[2]));
  out.Set("hasRgb", Napi::Boolean::New(env, hit.has_rgb));
  out.Set("rgb", make_arr3(hit.rgb[0], hit.rgb[1], hit.rgb[2]));
  out.Set("hasNormal", Napi::Boolean::New(env, hit.has_normal));
  out.Set("normal", make_arr3(hit.normal[0], hit.normal[1], hit.normal[2]));
  out.Set("scalar", Napi::Number::New(env, hit.scalar));
  out.Set("hasIntensity", Napi::Boolean::New(env, hit.has_intensity));
  out.Set("intensity", Napi::Number::New(env, hit.intensity));
  out.Set("hasClassification", Napi::Boolean::New(env, hit.has_classification));
  out.Set("classification", Napi::Number::New(env, hit.classification));
  out.Set("label", Napi::String::New(env, hit.label));

  Napi::Object sf_obj = Napi::Object::New(env);
  for (const auto& kv : hit.scalar_fields) {
    sf_obj.Set(kv.first, Napi::Number::New(env, kv.second));
  }
  out.Set("scalarFields", sf_obj);
  out.Set("rayT", Napi::Number::New(env, hit.ray_t));
  out.Set("perpDistance", Napi::Number::New(env, hit.perp_distance));
  out.Set("elapsedMs", Napi::Number::New(env, hit.elapsed_ms));
  out.Set("visitedNodes", Napi::Number::New(env, hit.visited_nodes));
  return out;
      });
}

Napi::Value SampleElevationProfile(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 4 || !info[0].IsNumber() || !info[1].IsArray() || !info[2].IsNumber()) {
    return rejected(env, "Expected (octreeId, polylineWorld, corridorWidth, numBins, modelMatrix?, worldOrigin?)");
  }
  auto tree = cnori::CloudRegistry::global().get_octree(info[0].As<Napi::Number>().Uint32Value());
  if (!tree) return rejected(env, "Octree ID not found");
  Napi::Array poly_arr = info[1].As<Napi::Array>();
  std::vector<std::array<double, 3>> poly;
  poly.reserve(poly_arr.Length());
  for (uint32_t i = 0; i < poly_arr.Length(); ++i) {
    poly.push_back(parse_vec3(poly_arr.Get(i)));
  }
  const double corridor = info[2].As<Napi::Number>().DoubleValue();
  const uint32_t bins = info[3].As<Napi::Number>().Uint32Value();
  const auto model_mat = (info.Length() >= 5) ? parse_mat16_or_identity(info[4]) : parse_mat16_or_identity(env.Null());
  // BL-074: the scene frame's absolute origin, when the model matrix maps into the scene frame.
  std::optional<std::array<double, 3>> world_origin;
  if (info.Length() >= 6 && info[5].IsArray()) world_origin = parse_vec3(info[5]);

  return queue_lambda<cnori::ElevationProfileResult>(
      env, "cnori_profile",
      [tree, model_mat, poly = std::move(poly), corridor, bins, world_origin]() {
        return cnori::sample_elevation_profile(*tree, model_mat, poly, corridor, bins, world_origin);
      },
      [](Napi::Env env, cnori::ElevationProfileResult& prof) -> Napi::Value {
  Napi::Object out = Napi::Object::New(env);
  out.Set("ok", Napi::Boolean::New(env, prof.ok));
  out.Set("totalLength", Napi::Number::New(env, prof.total_length));
  out.Set("minZ", Napi::Number::New(env, prof.min_z));
  out.Set("maxZ", Napi::Number::New(env, prof.max_z));
  out.Set("globalZShift", Napi::Number::New(env, prof.global_z_shift));
  out.Set("totalSamples", Napi::Number::New(env, static_cast<double>(prof.total_samples)));
  out.Set("elapsedMs", Napi::Number::New(env, prof.elapsed_ms));

  Napi::Array arr = Napi::Array::New(env, prof.bins.size());
  for (size_t i = 0; i < prof.bins.size(); ++i) {
    const auto& b = prof.bins[i];
    Napi::Object bo = Napi::Object::New(env);
    bo.Set("distance", Napi::Number::New(env, b.distance));
    bo.Set("minZ", Napi::Number::New(env, b.min_z));
    bo.Set("meanZ", Napi::Number::New(env, b.mean_z));
    bo.Set("maxZ", Napi::Number::New(env, b.max_z));
    bo.Set("worldX", Napi::Number::New(env, b.world_x));
    bo.Set("worldY", Napi::Number::New(env, b.world_y));
    bo.Set("count", Napi::Number::New(env, b.count));
    arr.Set(static_cast<uint32_t>(i), bo);
  }
  out.Set("bins", arr);
  return out;
      });
}

class ClipBoxWorker : public Napi::AsyncWorker {
public:
  ClipBoxWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      cnori::OrientedClipBox box,
      std::array<double, 16> model_mat,
      bool split_outside,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        box_(box),
        model_mat_(model_mat),
        split_outside_(split_outside),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::clip_cloud_by_box(*cloud_, box_, model_mat_, split_outside_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      if (!res_.inside.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.inside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
      if (res_.has_outside && !res_.outside.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.outside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Clip box")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    Napi::Array arr = Napi::Array::New(env, created_.size());
    for (size_t i = 0; i < created_.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, created_[i]));
    }
    out.Set("clouds", arr);
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  cnori::OrientedClipBox box_;
  std::array<double, 16> model_mat_;
  bool split_outside_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::ScalarFilterResult res_;
  std::vector<cnori::CloudSummary> created_;
};

Napi::Value ClipCloudByBoxAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, clipBox, modelMatrix?, splitOutside?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  const auto box = parse_clip_box(info[1].As<Napi::Object>());
  const auto model_mat = (info.Length() >= 3) ? parse_mat16_or_identity(info[2]) : parse_mat16_or_identity(env.Null());
  const bool split = (info.Length() >= 4 && info[3].IsBoolean()) ? info[3].As<Napi::Boolean>().Value() : false;

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new ClipBoxWorker(env, std::move(cloud), box, model_mat, split, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class RepeatSliceWorker : public Napi::AsyncWorker {
public:
  RepeatSliceWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      cnori::RepeatSliceOptions opts,
      std::array<double, 16> model_mat,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        opts_(opts),
        model_mat_(model_mat),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::repeat_slice_cloud(*cloud_, opts_, model_mat_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      created_.reserve(res_.slices.size());
      for (auto& sc : res_.slices) {
        if (!sc.empty()) {
          const uint32_t id = cnori::CloudRegistry::global().add(std::move(sc));
          created_.push_back(cnori::CloudRegistry::global().summarize(id));
        }
      }
      res_.slices.clear();
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Repeat slice")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    Napi::Array clouds_arr = Napi::Array::New(env, created_.size());
    for (size_t i = 0; i < created_.size(); ++i) {
      clouds_arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, created_[i]));
    }
    out.Set("clouds", clouds_arr);

    Napi::Array contours_arr = Napi::Array::New(env, res_.contours.size());
    for (size_t i = 0; i < res_.contours.size(); ++i) {
      const auto& c = res_.contours[i];
      Napi::Object co = Napi::Object::New(env);
      co.Set("axisOffset", Napi::Number::New(env, c.axis_offset));
      co.Set("pointCount", Napi::Number::New(env, static_cast<double>(c.point_count)));
      Napi::Array pts = Napi::Array::New(env, c.world_points.size());
      for (size_t k = 0; k < c.world_points.size(); ++k) {
        Napi::Array pt = Napi::Array::New(env, 3);
        pt.Set(0u, Napi::Number::New(env, c.world_points[k][0]));
        pt.Set(1u, Napi::Number::New(env, c.world_points[k][1]));
        pt.Set(2u, Napi::Number::New(env, c.world_points[k][2]));
        pts.Set(static_cast<uint32_t>(k), pt);
      }
      co.Set("worldPoints", pts);
      contours_arr.Set(static_cast<uint32_t>(i), co);
    }
    out.Set("contours", contours_arr);
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  cnori::RepeatSliceOptions opts_;
  std::array<double, 16> model_mat_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::RepeatSliceResult res_;
  std::vector<cnori::CloudSummary> created_;
};

Napi::Value RepeatSliceCloudAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, sliceOpts, modelMatrix?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  Napi::Object o = info[1].As<Napi::Object>();
  cnori::RepeatSliceOptions opts{};
  if (o.Has("origin")) opts.origin = parse_vec3(o.Get("origin"));
  if (o.Has("axis")) opts.axis = parse_vec3(o.Get("axis"), {0.0, 0.0, 1.0});
  if (o.Has("startOffset")) opts.start_offset = o.Get("startOffset").ToNumber().DoubleValue();
  if (o.Has("endOffset")) opts.end_offset = o.Get("endOffset").ToNumber().DoubleValue();
  if (o.Has("step")) opts.step = o.Get("step").ToNumber().DoubleValue();
  if (o.Has("thickness")) opts.thickness = o.Get("thickness").ToNumber().DoubleValue();
  if (o.Has("extractContours")) opts.extract_contours = o.Get("extractContours").ToBoolean().Value();
  if (o.Has("clipBox") && o.Get("clipBox").IsObject()) {
    opts.use_clip_box = true;
    opts.clip_box = parse_clip_box(o.Get("clipBox").As<Napi::Object>());
  }
  const auto model_mat = (info.Length() >= 3) ? parse_mat16_or_identity(info[2]) : parse_mat16_or_identity(env.Null());

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new RepeatSliceWorker(env, std::move(cloud), opts, model_mat, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class SegmentPolygonWorker : public Napi::AsyncWorker {
public:
  SegmentPolygonWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      std::array<double, 16> vp_col,
      std::array<double, 16> model_row,
      std::vector<float> poly_x,
      std::vector<float> poly_y,
      bool depth_zero_to_one,
      cnori::SegmentMode mode,
      bool has_clip,
      cnori::OrientedClipBox clip_box,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        vp_col_(vp_col),
        model_row_(model_row),
        poly_x_(std::move(poly_x)),
        poly_y_(std::move(poly_y)),
        depth_zero_to_one_(depth_zero_to_one),
        mode_(mode),
        has_clip_(has_clip),
        clip_box_(clip_box),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::segment_cloud_polygon(
        *cloud_, vp_col_, model_row_, poly_x_, poly_y_, depth_zero_to_one_, mode_,
        has_clip_ ? &clip_box_ : nullptr, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      if (res_.has_inside && !res_.inside.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.inside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
      if (res_.has_outside && !res_.outside.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.outside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Polygon segmentation")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    Napi::Array arr = Napi::Array::New(env, created_.size());
    for (size_t i = 0; i < created_.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, created_[i]));
    }
    out.Set("clouds", arr);
    out.Set("selectedCount", Napi::Number::New(env, static_cast<double>(res_.selected_count)));
    out.Set("totalCount", Napi::Number::New(env, static_cast<double>(res_.total_count)));
    out.Set("bitmaskBytes", Napi::Number::New(env, static_cast<double>(res_.packed_bitmask.size())));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  std::array<double, 16> vp_col_;
  std::array<double, 16> model_row_;
  std::vector<float> poly_x_;
  std::vector<float> poly_y_;
  bool depth_zero_to_one_;
  cnori::SegmentMode mode_;
  bool has_clip_;
  cnori::OrientedClipBox clip_box_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::SegmentCloudResult res_;
  std::vector<cnori::CloudSummary> created_;
};

Napi::Value SegmentCloudPolygonAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  Napi::Object p = info[1].As<Napi::Object>();

  const auto vp_col = parse_mat16_or_identity(p.Get("vpColMajor"));
  const auto model_row = p.Has("modelMatrix") ? parse_mat16_or_identity(p.Get("modelMatrix")) : parse_mat16_or_identity(env.Null());
  const bool depth_z01 = p.Has("depthZeroToOne") ? p.Get("depthZeroToOne").ToBoolean().Value() : true;
  const auto mode = p.Has("mode") ? parse_segment_mode(p.Get("mode").ToString().Utf8Value()) : cnori::SegmentMode::KeepInside;

  std::vector<float> px, py;
  if (p.Has("polyNdcX") && p.Get("polyNdcX").IsArray()) {
    auto a = p.Get("polyNdcX").As<Napi::Array>();
    px.reserve(a.Length());
    for (uint32_t i = 0; i < a.Length(); ++i) px.push_back(a.Get(i).ToNumber().FloatValue());
  }
  if (p.Has("polyNdcY") && p.Get("polyNdcY").IsArray()) {
    auto a = p.Get("polyNdcY").As<Napi::Array>();
    py.reserve(a.Length());
    for (uint32_t i = 0; i < a.Length(); ++i) py.push_back(a.Get(i).ToNumber().FloatValue());
  }

  bool has_clip = false;
  cnori::OrientedClipBox clip_box{};
  if (p.Has("clipBox") && p.Get("clipBox").IsObject()) {
    has_clip = true;
    clip_box = parse_clip_box(p.Get("clipBox").As<Napi::Object>());
  }

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new SegmentPolygonWorker(
      env, std::move(cloud), vp_col, model_row, std::move(px), std::move(py),
      depth_z01, mode, has_clip, clip_box, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class SegmentBrushWorker : public Napi::AsyncWorker {
public:
  SegmentBrushWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      std::vector<cnori::SphereBrushStroke> strokes,
      std::array<double, 16> model_row,
      cnori::SegmentMode mode,
      bool has_clip,
      cnori::OrientedClipBox clip_box,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        strokes_(std::move(strokes)),
        model_row_(model_row),
        mode_(mode),
        has_clip_(has_clip),
        clip_box_(clip_box),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::segment_cloud_brush(
        *cloud_, strokes_, model_row_, mode_,
        has_clip_ ? &clip_box_ : nullptr, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      if (res_.has_inside && !res_.inside.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.inside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
      if (res_.has_outside && !res_.outside.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.outside));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Brush segmentation")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    Napi::Array arr = Napi::Array::New(env, created_.size());
    for (size_t i = 0; i < created_.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, created_[i]));
    }
    out.Set("clouds", arr);
    out.Set("selectedCount", Napi::Number::New(env, static_cast<double>(res_.selected_count)));
    out.Set("totalCount", Napi::Number::New(env, static_cast<double>(res_.total_count)));
    out.Set("bitmaskBytes", Napi::Number::New(env, static_cast<double>(res_.packed_bitmask.size())));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  std::vector<cnori::SphereBrushStroke> strokes_;
  std::array<double, 16> model_row_;
  cnori::SegmentMode mode_;
  bool has_clip_;
  cnori::OrientedClipBox clip_box_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::SegmentCloudResult res_;
  std::vector<cnori::CloudSummary> created_;
};

Napi::Value SegmentCloudBrushAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  Napi::Object p = info[1].As<Napi::Object>();

  std::vector<cnori::SphereBrushStroke> strokes;
  if (p.Has("strokes") && p.Get("strokes").IsArray()) {
    auto arr = p.Get("strokes").As<Napi::Array>();
    strokes.reserve(arr.Length());
    for (uint32_t i = 0; i < arr.Length(); ++i) {
      if (!arr.Get(i).IsObject()) continue;
      auto so = arr.Get(i).As<Napi::Object>();
      cnori::SphereBrushStroke st{};
      if (so.Has("center")) st.center_world = parse_vec3(so.Get("center"));
      if (so.Has("radius")) st.radius = so.Get("radius").ToNumber().DoubleValue();
      if (so.Has("erase")) st.erase = so.Get("erase").ToBoolean().Value();
      strokes.push_back(st);
    }
  }
  const auto model_row = p.Has("modelMatrix") ? parse_mat16_or_identity(p.Get("modelMatrix")) : parse_mat16_or_identity(env.Null());
  const auto mode = p.Has("mode") ? parse_segment_mode(p.Get("mode").ToString().Utf8Value()) : cnori::SegmentMode::KeepInside;

  bool has_clip = false;
  cnori::OrientedClipBox clip_box{};
  if (p.Has("clipBox") && p.Get("clipBox").IsObject()) {
    has_clip = true;
    clip_box = parse_clip_box(p.Get("clipBox").As<Napi::Object>());
  }

  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new SegmentBrushWorker(
      env, std::move(cloud), std::move(strokes), model_row, mode, has_clip, clip_box, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

// -----------------------------------------------------------------------------
// Phase 5 Native Operations: Subsampling, SOR/ROR/Noise/Duplicates,
// Normals & Dip-HSV, 17 Geometric Features, Connected Components,
// Smooth Region Growing, SF Calculator, and Cloud DNA Auto-Tuner
// -----------------------------------------------------------------------------

class SubsampleWorker : public Napi::AsyncWorker {
public:
  SubsampleWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      cnori::OctreePtr octree,
      std::string mode,
      size_t target_count,
      float min_dist,
      uint32_t max_level,
      uint32_t seed,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        octree_(std::move(octree)),
        mode_(std::move(mode)),
        target_count_(target_count),
        min_dist_(min_dist),
        max_level_(max_level),
        seed_(seed),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    if (mode_ == "spatial" && cloud_) {
      res_ = cnori::subsample_spatial(*cloud_, min_dist_, token_.get(), &reporter);
    } else if (mode_ == "octree" && octree_) {
      res_ = cnori::subsample_octree_level(*octree_, max_level_, token_.get(), &reporter, cloud_.get());
    } else if (cloud_) {
      res_ = cnori::subsample_random(*cloud_, target_count_, seed_, token_.get(), &reporter);
    } else {
      res_.error = "Missing source cloud or octree for subsampling";
      return;
    }
    if (!stop_before_commit(res_, token_)) {
      const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.cloud));
      created_ = cnori::CloudRegistry::global().summarize(id);
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Subsampling")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, created_));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  cnori::OctreePtr octree_;
  std::string mode_;
  size_t target_count_;
  float min_dist_;
  uint32_t max_level_;
  uint32_t seed_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::SubsampleResult res_;
  cnori::CloudSummary created_;
};

Napi::Value SubsampleCloudAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudIdOrNull, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  cnori::CloudVersionPtr cloud;
  if (info[0].IsNumber()) {
    cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  }
  Napi::Object p = info[1].As<Napi::Object>();
  const std::string mode = p.Has("mode") ? p.Get("mode").ToString().Utf8Value() : "random";
  const size_t target_count = p.Has("targetCount") ? static_cast<size_t>(std::max<int64_t>(1, p.Get("targetCount").ToNumber().Int64Value())) : 100'000;
  const float min_dist = p.Has("minDistance") ? p.Get("minDistance").ToNumber().FloatValue() : 0.05f;
  const uint32_t max_level = p.Has("maxLevel") ? p.Get("maxLevel").ToNumber().Uint32Value() : 3u;
  const uint32_t seed = p.Has("seed") ? p.Get("seed").ToNumber().Uint32Value() : 42u;

  cnori::OctreePtr octree;
  if (p.Has("octreeId") && p.Get("octreeId").IsNumber()) {
    octree = cnori::CloudRegistry::global().get_octree(p.Get("octreeId").ToNumber().Uint32Value());
  }

  auto deferred = Napi::Promise::Deferred::New(env);
  if (mode != "octree" && !cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  if (mode == "octree" && !octree) {
    deferred.Reject(Napi::Error::New(env, "Octree ID not found").Value());
    return deferred.Promise();
  }

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new SubsampleWorker(
      env, std::move(cloud), std::move(octree), mode, target_count, min_dist, max_level, seed, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class OutlierFilterWorker : public Napi::AsyncWorker {
public:
  OutlierFilterWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      std::string method,
      uint32_t k,
      double n_sigma,
      float radius,
      uint32_t min_nb,
      cnori::NoiseFilterOptions noise_opts,
      float dup_eps,
      bool split_outliers,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        method_(std::move(method)),
        k_(k),
        n_sigma_(n_sigma),
        radius_(radius),
        min_nb_(min_nb),
        noise_opts_(noise_opts),
        dup_eps_(dup_eps),
        split_outliers_(split_outliers),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    if (method_ == "ror") {
      res_ = cnori::filter_ror(*cloud_, radius_, min_nb_, split_outliers_, token_.get(), &reporter);
    } else if (method_ == "noise") {
      noise_opts_.split_outliers = split_outliers_;
      res_ = cnori::filter_noise_plane(*cloud_, noise_opts_, token_.get(), &reporter);
    } else if (method_ == "duplicates") {
      res_ = cnori::remove_duplicate_points(*cloud_, dup_eps_, token_.get(), &reporter);
    } else {
      res_ = cnori::filter_sor(*cloud_, k_, n_sigma_, split_outliers_, token_.get(), &reporter);
    }
    if (!stop_before_commit(res_, token_)) {
      if (!res_.inliers.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.inliers));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
      if (res_.has_outliers && !res_.outliers.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.outliers));
        created_.push_back(cnori::CloudRegistry::global().summarize(id));
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Outlier filter")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    Napi::Array arr = Napi::Array::New(env, created_.size());
    for (size_t i = 0; i < created_.size(); ++i) arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, created_[i]));
    out.Set("clouds", arr);
    out.Set("removedCount", Napi::Number::New(env, static_cast<double>(res_.removed_count)));
    out.Set("thresholdUsed", Napi::Number::New(env, res_.threshold_used));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  std::string method_;
  uint32_t k_;
  double n_sigma_;
  float radius_;
  uint32_t min_nb_;
  cnori::NoiseFilterOptions noise_opts_;
  float dup_eps_;
  bool split_outliers_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::FilterStatsResult res_;
  std::vector<cnori::CloudSummary> created_;
};

Napi::Value FilterOutliersAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }

  Napi::Object p = info[1].As<Napi::Object>();
  const std::string method = p.Has("method") ? p.Get("method").ToString().Utf8Value() : "sor";
  const uint32_t k = p.Has("k") ? p.Get("k").ToNumber().Uint32Value() : 6u;
  const double n_sigma = p.Has("nSigma") ? p.Get("nSigma").ToNumber().DoubleValue() : 1.0;
  const float radius = p.Has("radius") ? p.Get("radius").ToNumber().FloatValue() : 0.25f;
  const uint32_t min_nb = p.Has("minNeighbors") ? p.Get("minNeighbors").ToNumber().Uint32Value() : 4u;
  const float dup_eps = p.Has("epsilon") ? p.Get("epsilon").ToNumber().FloatValue() : 1e-5f;
  const bool split = p.Has("splitOutliers") ? p.Get("splitOutliers").ToBoolean().Value() : false;

  cnori::NoiseFilterOptions nopts{};
  nopts.use_knn = p.Has("useKnn") ? p.Get("useKnn").ToBoolean().Value() : false;
  nopts.k_neighbors = k;
  nopts.radius = radius;
  nopts.use_quadric = p.Has("useQuadric") ? p.Get("useQuadric").ToBoolean().Value() : false;
  nopts.relative_error = p.Has("relativeError") ? p.Get("relativeError").ToBoolean().Value() : true;
  nopts.max_error = p.Has("maxError") ? p.Get("maxError").ToNumber().DoubleValue() : 1.0;
  nopts.remove_isolated = p.Has("removeIsolated") ? p.Get("removeIsolated").ToBoolean().Value() : true;

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new OutlierFilterWorker(
      env, std::move(cloud), method, k, n_sigma, radius, min_nb, nopts, dup_eps, split, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class NormalsWorker : public Napi::AsyncWorker {
public:
  NormalsWorker(
      Napi::Env env,
      uint32_t cloud_id,
      cnori::CloudVersionPtr cloud,
      cnori::NormalEstimationOptions opts,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_id_(cloud_id),
        cloud_(std::move(cloud)),
        opts_(opts),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    cnori::PointCloud next = *cloud_;  // ADR-0002: private copy, columns shared until written
    auto reporter = job_reporter(job_id_);
    res_ = cnori::estimate_normals(next, opts_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const std::string err = commit_cloud(cloud_id_, cloud_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = err;
      } else {
        summary_ = cnori::CloudRegistry::global().summarize(cloud_id_);
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Normal estimation")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    out.Set("orientedCount", Napi::Number::New(env, static_cast<double>(res_.oriented_count)));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  uint32_t cloud_id_;
  cnori::CloudVersionPtr cloud_;
  cnori::NormalEstimationOptions opts_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::NormalEstimationResult res_;
  cnori::CloudSummary summary_;
};

Napi::Value EstimateNormalsAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }

  Napi::Object p = info[1].As<Napi::Object>();
  cnori::NormalEstimationOptions opts{};
  if (p.Has("model")) {
    const std::string m = p.Get("model").ToString().Utf8Value();
    if (m == "quadric") opts.model = cnori::NormalModel::Quadric;
    else if (m == "triangulation") opts.model = cnori::NormalModel::Triangulation;
    else opts.model = cnori::NormalModel::Plane;
  }
  if (p.Has("useKnn")) opts.use_knn = p.Get("useKnn").ToBoolean().Value();
  if (p.Has("k")) opts.k_neighbors = p.Get("k").ToNumber().Uint32Value();
  if (p.Has("radius")) opts.radius = p.Get("radius").ToNumber().FloatValue();
  if (p.Has("convertToDipHsv")) opts.convert_to_dip_hsv = p.Get("convertToDipHsv").ToBoolean().Value();
  if (p.Has("orient")) {
    const std::string o = p.Get("orient").ToString().Utf8Value();
    if (o == "+z") opts.orient = cnori::NormalOrientMode::PlusZ;
    else if (o == "-z") opts.orient = cnori::NormalOrientMode::MinusZ;
    else if (o == "+x") opts.orient = cnori::NormalOrientMode::PlusX;
    else if (o == "-x") opts.orient = cnori::NormalOrientMode::MinusX;
    else if (o == "+y") opts.orient = cnori::NormalOrientMode::PlusY;
    else if (o == "-y") opts.orient = cnori::NormalOrientMode::MinusY;
    else if (o == "sensor") opts.orient = cnori::NormalOrientMode::SensorOrigin;
    else if (o == "none") opts.orient = cnori::NormalOrientMode::None;
    else opts.orient = cnori::NormalOrientMode::MinimumSpanningTree;
  }

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new NormalsWorker(env, cloud_id, std::move(cloud), opts, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class GeomFeaturesWorker : public Napi::AsyncWorker {
public:
  GeomFeaturesWorker(
      Napi::Env env,
      uint32_t cloud_id,
      cnori::CloudVersionPtr cloud,
      float radius,
      uint32_t mask,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_id_(cloud_id),
        cloud_(std::move(cloud)),
        radius_(radius),
        mask_(mask),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    cnori::PointCloud next = *cloud_;
    auto reporter = job_reporter(job_id_);
    res_ = cnori::compute_geometric_features(next, radius_, mask_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const std::string err = commit_cloud(cloud_id_, cloud_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = err;
      } else {
        summary_ = cnori::CloudRegistry::global().summarize(cloud_id_);
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Geometric features")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    Napi::Array arr = Napi::Array::New(env, res_.created_fields.size());
    for (size_t i = 0; i < res_.created_fields.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), Napi::String::New(env, res_.created_fields[i]));
    }
    out.Set("createdFields", arr);
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  uint32_t cloud_id_;
  cnori::CloudVersionPtr cloud_;
  float radius_;
  uint32_t mask_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::GeometricFeaturesResult res_;
  cnori::CloudSummary summary_;
};

Napi::Value ComputeGeometricFeaturesAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[0].IsNumber() || !info[1].IsNumber() || !info[2].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, radius, featureMask)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  const float radius = info[1].As<Napi::Number>().FloatValue();
  const uint32_t mask = info[2].As<Napi::Number>().Uint32Value();
  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new GeomFeaturesWorker(env, cloud_id, std::move(cloud), radius, mask, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class RegionGroupWorker : public Napi::AsyncWorker {
public:
  RegionGroupWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      bool is_region_grow,
      cnori::ConnectedComponentsOptions cc_opts,
      cnori::RegionGrowOptions rg_opts,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_(std::move(cloud)),
        is_region_grow_(is_region_grow),
        cc_opts_(cc_opts),
        rg_opts_(rg_opts),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = is_region_grow_
        ? cnori::region_grow_smooth_surfaces(*cloud_, rg_opts_, token_.get(), &reporter)
        : cnori::extract_connected_components(*cloud_, cc_opts_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      if (!res_.labeled_cloud.empty()) {
        const uint32_t id = cnori::CloudRegistry::global().add(std::move(res_.labeled_cloud));
        labeled_summary_ = cnori::CloudRegistry::global().summarize(id);
        has_labeled_ = true;
      }
      for (auto& sc : res_.split_clouds) {
        if (!sc.empty()) {
          const uint32_t id = cnori::CloudRegistry::global().add(std::move(sc));
          split_summaries_.push_back(cnori::CloudRegistry::global().summarize(id));
        }
      }
      res_.split_clouds.clear();
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, is_region_grow_ ? "Region growing" : "Connected components")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("regionCount", Napi::Number::New(env, res_.region_count));
    out.Set("assignedPoints", Napi::Number::New(env, static_cast<double>(res_.assigned_points)));
    if (has_labeled_) out.Set("labeledCloud", cloud_summary_to_js(env, labeled_summary_));
    Napi::Array arr = Napi::Array::New(env, split_summaries_.size());
    for (size_t i = 0; i < split_summaries_.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, split_summaries_[i]));
    }
    out.Set("splitClouds", arr);
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  bool is_region_grow_;
  cnori::ConnectedComponentsOptions cc_opts_;
  cnori::RegionGrowOptions rg_opts_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::SegmentationGroupResult res_;
  bool has_labeled_ = false;
  cnori::CloudSummary labeled_summary_;
  std::vector<cnori::CloudSummary> split_summaries_;
};

Napi::Value ExtractConnectedComponentsAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  Napi::Object p = info[1].As<Napi::Object>();
  cnori::ConnectedComponentsOptions opts{};
  if (p.Has("voxelSize")) opts.voxel_size = p.Get("voxelSize").ToNumber().FloatValue();
  if (p.Has("minPoints")) opts.min_points = p.Get("minPoints").ToNumber().Uint32Value();
  if (p.Has("autoColor")) opts.auto_color = p.Get("autoColor").ToBoolean().Value();
  if (p.Has("splitClouds")) opts.split_clouds = p.Get("splitClouds").ToBoolean().Value();
  if (p.Has("maxSplitClouds")) opts.max_split_clouds = p.Get("maxSplitClouds").ToNumber().Uint32Value();

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new RegionGroupWorker(
      env, std::move(cloud), false, opts, {}, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value RegionGrowSmoothSurfacesAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expected (cloudId, params)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  Napi::Object p = info[1].As<Napi::Object>();
  cnori::RegionGrowOptions opts{};
  if (p.Has("searchRadius")) opts.search_radius = p.Get("searchRadius").ToNumber().FloatValue();
  if (p.Has("maxPlaneDist")) opts.max_plane_dist = p.Get("maxPlaneDist").ToNumber().FloatValue();
  if (p.Has("normalAngleDeg")) opts.normal_angle_deg = p.Get("normalAngleDeg").ToNumber().FloatValue();
  if (p.Has("minPoints")) opts.min_points = p.Get("minPoints").ToNumber().Uint32Value();
  if (p.Has("maxDiameter")) opts.max_diameter = p.Get("maxDiameter").ToNumber().FloatValue();
  if (p.Has("seedPointIndex") && p.Get("seedPointIndex").IsNumber()) {
    opts.seed_point_index = p.Get("seedPointIndex").ToNumber().Int64Value();
  }
  if (p.Has("autoColor")) opts.auto_color = p.Get("autoColor").ToBoolean().Value();
  if (p.Has("splitClouds")) opts.split_clouds = p.Get("splitClouds").ToBoolean().Value();
  if (p.Has("maxSplitClouds")) opts.max_split_clouds = p.Get("maxSplitClouds").ToNumber().Uint32Value();

  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new RegionGroupWorker(
      env, std::move(cloud), true, {}, opts, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class SfCalcWorker : public Napi::AsyncWorker {
public:
  SfCalcWorker(
      Napi::Env env,
      uint32_t cloud_id,
      cnori::CloudVersionPtr cloud,
      std::string expr,
      std::string out_name,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        cloud_id_(cloud_id),
        cloud_(std::move(cloud)),
        expr_(std::move(expr)),
        out_name_(std::move(out_name)),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    cnori::PointCloud next = *cloud_;
    auto reporter = job_reporter(job_id_);
    res_ = cnori::evaluate_sf_expression(next, expr_, out_name_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const std::string err = commit_cloud(cloud_id_, cloud_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = err;
      } else {
        summary_ = cnori::CloudRegistry::global().summarize(cloud_id_);
      }
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Scalar field calculator")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    out.Set("fieldName", Napi::String::New(env, res_.field_name));
    out.Set("min", Napi::Number::New(env, res_.min_val));
    out.Set("max", Napi::Number::New(env, res_.max_val));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  uint32_t cloud_id_;
  cnori::CloudVersionPtr cloud_;
  std::string expr_;
  std::string out_name_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::SfCalcResult res_;
  cnori::CloudSummary summary_;
};

Napi::Value EvaluateSfExpressionAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[0].IsNumber() || !info[1].IsString() || !info[2].IsString()) {
    Napi::TypeError::New(env, "Expected (cloudId, expression, outputFieldName)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t cloud_id = info[0].As<Napi::Number>().Uint32Value();
  auto cloud = cnori::CloudRegistry::global().get(cloud_id);
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new SfCalcWorker(
      env, cloud_id, std::move(cloud),
      info[1].As<Napi::String>().Utf8Value(),
      info[2].As<Napi::String>().Utf8Value(),
      job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class CloudDnaWorker : public Napi::AsyncWorker {
public:
  CloudDnaWorker(
      Napi::Env env,
      cnori::CloudVersionPtr cloud,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    rep_ = cnori::compute_cloud_dna(*cloud_, token_.get(), &reporter);
    if (token_->is_cancelled()) rep_.cancelled = true;
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (rep_.cancelled) {
      deferred_.Reject(Napi::Error::New(env, cancelled_message("Cloud DNA")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("ok", Napi::Boolean::New(env, rep_.ok));
    out.Set("pointCount", Napi::Number::New(env, static_cast<double>(rep_.point_count)));
    out.Set("spacingP10", Napi::Number::New(env, rep_.spacing_p10));
    out.Set("spacingP50", Napi::Number::New(env, rep_.spacing_p50));
    out.Set("spacingP90", Napi::Number::New(env, rep_.spacing_p90));
    out.Set("spacingP99", Napi::Number::New(env, rep_.spacing_p99));
    out.Set("surfaceDensity", Napi::Number::New(env, rep_.surface_density_pts_m2));
    out.Set("medianRoughness", Napi::Number::New(env, rep_.median_roughness));
    out.Set("bboxDiagonal", Napi::Number::New(env, rep_.bbox_diagonal));
    out.Set("hasBimodalIntensity", Napi::Boolean::New(env, rep_.has_bimodal_intensity));
    out.Set("intensityOtsuCutoff", Napi::Number::New(env, rep_.intensity_otsu_cutoff));
    out.Set("recSorK", Napi::Number::New(env, rep_.rec_sor_k));
    out.Set("recSorSigma", Napi::Number::New(env, rep_.rec_sor_sigma));
    out.Set("recRorRadius", Napi::Number::New(env, rep_.rec_ror_radius));
    out.Set("recRorMinNeighbors", Napi::Number::New(env, rep_.rec_ror_min_neighbors));
    out.Set("recNoiseRadius", Napi::Number::New(env, rep_.rec_noise_radius));
    out.Set("recNoiseMaxError", Napi::Number::New(env, rep_.rec_noise_max_error));
    out.Set("recSubsampleMinDist", Napi::Number::New(env, rep_.rec_subsample_min_dist));
    out.Set("recNormalRadius", Napi::Number::New(env, rep_.rec_normal_radius));
    out.Set("recCcVoxelSize", Napi::Number::New(env, rep_.rec_cc_voxel_size));

    Napi::Array warns = Napi::Array::New(env, rep_.warnings.size());
    for (size_t i = 0; i < rep_.warnings.size(); ++i) {
      warns.Set(static_cast<uint32_t>(i), Napi::String::New(env, rep_.warnings[i]));
    }
    out.Set("warnings", warns);
    out.Set("elapsedMs", Napi::Number::New(env, rep_.elapsed_ms));
    deferred_.Resolve(out);
  }

  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }

private:
  cnori::CloudVersionPtr cloud_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::CloudDnaReport rep_;
};

Napi::Value ComputeCloudDnaAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected cloudId").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new CloudDnaWorker(env, std::move(cloud), job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

// -----------------------------------------------------------------------------
// Phase 6 Native Operations: Triangle Mesh Engine & I/O, Point-Pair / TargetID
// Registration, ICP, Cloud-to-Cloud (C2C), Signed C2M, and M3C2
// -----------------------------------------------------------------------------

Napi::Object mesh_summary_to_js(Napi::Env env, const cnori::MeshSummary& s) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("id", Napi::Number::New(env, s.id));
  o.Set("name", Napi::String::New(env, s.name));
  o.Set("sourcePath", Napi::String::New(env, s.source_path));
  o.Set("vertexCount", Napi::Number::New(env, static_cast<double>(s.vertex_count)));
  o.Set("triangleCount", Napi::Number::New(env, static_cast<double>(s.triangle_count)));
  o.Set("hasNormals", Napi::Boolean::New(env, s.has_normals));
  o.Set("hasRgb", Napi::Boolean::New(env, s.has_rgb));
  o.Set("surfaceArea", Napi::Number::New(env, s.surface_area));
  o.Set("signedVolume", Napi::Number::New(env, s.signed_volume));

  Napi::Array gs = Napi::Array::New(env, 3);
  gs.Set(0u, Napi::Number::New(env, s.global_shift[0]));
  gs.Set(1u, Napi::Number::New(env, s.global_shift[1]));
  gs.Set(2u, Napi::Number::New(env, s.global_shift[2]));
  o.Set("globalShift", gs);
  o.Set("localBounds", aabb3f_to_js(env, s.local_bounds));
  o.Set("globalBounds", aabb3d_to_js(env, s.global_bounds));

  Napi::Array sfs = Napi::Array::New(env, s.scalar_field_names.size());
  for (size_t i = 0; i < s.scalar_field_names.size(); ++i) {
    sfs.Set(static_cast<uint32_t>(i), Napi::String::New(env, s.scalar_field_names[i]));
  }
  o.Set("scalarFields", sfs);
  return o;
}

cnori::AlignConstraints parse_align_constraints(Napi::Value val) {
  cnori::AlignConstraints c{};
  if (!val.IsObject()) return c;
  Napi::Object o = val.As<Napi::Object>();
  if (o.Has("adjustScale")) c.adjust_scale = o.Get("adjustScale").ToBoolean().Value();
  if (o.Has("translateX")) c.translate_x = o.Get("translateX").ToBoolean().Value();
  if (o.Has("translateY")) c.translate_y = o.Get("translateY").ToBoolean().Value();
  if (o.Has("translateZ")) c.translate_z = o.Get("translateZ").ToBoolean().Value();
  if (o.Has("rotationLock")) {
    const std::string rl = o.Get("rotationLock").ToString().Utf8Value();
    if (rl == "x") c.rotation_lock = cnori::RotationLock::OnlyX;
    else if (rl == "y") c.rotation_lock = cnori::RotationLock::OnlyY;
    else if (rl == "z") c.rotation_lock = cnori::RotationLock::OnlyZ;
    else if (rl == "none") c.rotation_lock = cnori::RotationLock::None;
    else c.rotation_lock = cnori::RotationLock::Free;
  }
  return c;
}

Napi::Object align_result_to_js(Napi::Env env, const cnori::PointPairAlignResult& r) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("ok", Napi::Boolean::New(env, r.ok));
  o.Set("error", Napi::String::New(env, r.error));
  Napi::Array mat = Napi::Array::New(env, 16);
  for (uint32_t i = 0; i < 16; ++i) mat.Set(i, Napi::Number::New(env, r.transform[i]));
  o.Set("transform", mat);
  o.Set("scale", Napi::Number::New(env, r.scale));
  o.Set("rms", Napi::Number::New(env, r.rms));
  o.Set("pairCount", Napi::Number::New(env, r.pair_count));
  o.Set("report", Napi::String::New(env, r.report));
  o.Set("elapsedMs", Napi::Number::New(env, r.elapsed_ms));

  Napi::Array resArr = Napi::Array::New(env, r.residuals.size());
  for (size_t i = 0; i < r.residuals.size(); ++i) {
    const auto& x = r.residuals[i];
    Napi::Object ro = Napi::Object::New(env);
    ro.Set("label", Napi::String::New(env, x.label));
    ro.Set("dx", Napi::Number::New(env, x.dx));
    ro.Set("dy", Napi::Number::New(env, x.dy));
    ro.Set("dz", Napi::Number::New(env, x.dz));
    ro.Set("horzErr", Napi::Number::New(env, x.horz_err));
    ro.Set("vertErr", Napi::Number::New(env, x.vert_err));
    ro.Set("err3d", Napi::Number::New(env, x.err_3d));
    ro.Set("enabled", Napi::Boolean::New(env, x.enabled));
    Napi::Array rp = Napi::Array::New(env, 3);
    Napi::Array ap = Napi::Array::New(env, 3);
    for (uint32_t k = 0; k < 3; ++k) {
      rp.Set(k, Napi::Number::New(env, x.ref_pt[k]));
      ap.Set(k, Napi::Number::New(env, x.aligned_pt[k]));
    }
    ro.Set("refPt", rp);
    ro.Set("alignedPt", ap);
    resArr.Set(static_cast<uint32_t>(i), ro);
  }
  o.Set("residuals", resArr);
  return o;
}

Napi::Object distance_stats_to_js(Napi::Env env, const cnori::DistanceStatsResult& r) {
  Napi::Object o = Napi::Object::New(env);
  o.Set("ok", Napi::Boolean::New(env, r.ok));
  o.Set("primaryScalarField", Napi::String::New(env, r.primary_scalar_field));
  Napi::Array sfs = Napi::Array::New(env, r.scalar_fields_added.size());
  for (size_t i = 0; i < r.scalar_fields_added.size(); ++i) {
    sfs.Set(static_cast<uint32_t>(i), Napi::String::New(env, r.scalar_fields_added[i]));
  }
  o.Set("scalarFieldsAdded", sfs);
  o.Set("validCount", Napi::Number::New(env, static_cast<double>(r.valid_count)));
  o.Set("minVal", Napi::Number::New(env, r.min_val));
  o.Set("maxVal", Napi::Number::New(env, r.max_val));
  o.Set("mean", Napi::Number::New(env, r.mean));
  o.Set("stdDev", Napi::Number::New(env, r.std_dev));
  o.Set("rms", Napi::Number::New(env, r.rms));
  o.Set("elapsedMs", Napi::Number::New(env, r.elapsed_ms));
  return o;
}

class LoadMeshWorker : public JobWorker {
public:
  LoadMeshWorker(Napi::Env env, std::string path, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), path_(std::move(path)) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::load_triangle_mesh(path_, true, token_.get(), &reporter);
    if (stop_before_commit(res_, token_)) return;
    const uint32_t id = cnori::CloudRegistry::global().add_mesh(std::move(res_.mesh));
    summary_ = cnori::CloudRegistry::global().summarize_mesh(id);
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Loading mesh"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("mesh", mesh_summary_to_js(env, summary_));
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    out.Set("skippedParts", Napi::Number::New(env, static_cast<double>(res_.skipped_parts)));
    deferred_.Resolve(out);
  }
private:
  std::string path_;
  cnori::MeshLoadResult res_;
  cnori::MeshSummary summary_;
};

Napi::Value LoadMeshAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath string").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new LoadMeshWorker(env, info[0].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

/// H-31: reads a PLY header (vertex / face counts) so the UI can open a mesh PLY as a mesh. Async:
/// even a header read can block on a slow or network drive.
class ProbePlyWorker : public Napi::AsyncWorker {
public:
  ProbePlyWorker(Napi::Env env, std::string path, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), path_(std::move(path)), deferred_(deferred) {}
  void Execute() override { res_ = cnori::probe_ply(path_); }
  void OnOK() override {
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, res_.error).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("format", Napi::String::New(env, res_.format));
    out.Set("vertexCount", Napi::Number::New(env, static_cast<double>(res_.vertex_count)));
    out.Set("faceCount", Napi::Number::New(env, static_cast<double>(res_.face_count)));
    deferred_.Resolve(out);
  }
  void OnError(const Napi::Error& e) override { deferred_.Reject(e.Value()); }

private:
  std::string path_;
  Napi::Promise::Deferred deferred_;
  cnori::PlyProbe res_;
};

Napi::Value ProbePlyAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath string").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new ProbePlyWorker(env, info[0].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

class SaveMeshWorker : public JobWorker {
public:
  SaveMeshWorker(Napi::Env env, cnori::MeshVersionPtr mesh, std::string path, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), mesh_(std::move(mesh)), path_(std::move(path)) {}
  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    res_ = run_write(token_, &reporter, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      return cnori::save_triangle_mesh(*mesh_, path_, true, err, c, r);
    });
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Saving mesh"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("ok", Napi::Boolean::New(env, true));
    out.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(out);
  }
private:
  cnori::MeshVersionPtr mesh_;
  std::string path_;
  WriteOutcome res_;
  double elapsed_ms_ = 0.0;
};

Napi::Value SaveMeshAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Expected (meshId, filePath)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto mesh = cnori::CloudRegistry::global().get_mesh(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!mesh) {
    deferred.Reject(Napi::Error::New(env, "Mesh ID not found").Value());
    return deferred.Promise();
  }
  auto* worker = new SaveMeshWorker(env, std::move(mesh), info[1].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value CreateDemoMesh(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const std::string kind = (info.Length() >= 1 && info[0].IsString()) ? info[0].As<Napi::String>().Utf8Value() : "icosphere";
  const float radius = (info.Length() >= 2 && info[1].IsNumber()) ? info[1].As<Napi::Number>().FloatValue() : 5.0f;
  const uint32_t subdiv = (info.Length() >= 3 && info[2].IsNumber()) ? info[2].As<Napi::Number>().Uint32Value() : 3u;
  const std::string name = (info.Length() >= 4 && info[3].IsString()) ? info[3].As<Napi::String>().Utf8Value() : "";

  const int sub_i = static_cast<int>(std::min(subdiv, 5u));
  return queue_lambda<cnori::MeshSummary>(
      env, "cnori_demo_mesh",
      [kind, radius, sub_i, name]() {
        cnori::TriangleMesh mesh = (kind == "plane")
            ? cnori::make_plane_mesh(radius * 2.0f, radius * 2.0f, std::max(1, sub_i * 4), std::max(1, sub_i * 4))
            : cnori::make_icosphere_mesh(radius, sub_i);
        if (!name.empty()) mesh.name = name;
        else if (mesh.name.empty()) mesh.name = (kind == "plane") ? "Plane_Mesh" : "Sphere_Mesh";
        auto& reg = cnori::CloudRegistry::global();
        const uint32_t id = reg.add_mesh(std::move(mesh));
        return reg.summarize_mesh(id);
      },
      [](Napi::Env e, cnori::MeshSummary& sm) -> Napi::Value { return mesh_summary_to_js(e, sm); });
}

Napi::Value RemoveMesh(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return Napi::Boolean::New(env, false);
  return Napi::Boolean::New(env, cnori::CloudRegistry::global().remove_mesh(info[0].As<Napi::Number>().Uint32Value()));
}

Napi::Value ApplyTransformToMesh(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsArray()) {
    return rejected(env, "Expected (meshId, mat16RowMajor, applyToGlobal?)");
  }
  const uint32_t mesh_id = info[0].As<Napi::Number>().Uint32Value();
  if (!cnori::CloudRegistry::global().get_mesh(mesh_id)) return rejected(env, "Mesh ID not found");
  const auto mat = parse_mat16_or_identity(info[1]);
  const bool apply_global = (info.Length() >= 3 && info[2].IsBoolean()) ? info[2].As<Napi::Boolean>().Value() : true;
  return queue_lambda<cnori::MeshSummary>(
      env, "cnori_transform_mesh",
      [mesh_id, mat, apply_global]() {
        auto& reg = cnori::CloudRegistry::global();
        for (int attempt = 0; attempt < kTransformRebaseAttempts; ++attempt) {  // rebase, as for clouds
          const auto base = reg.get_mesh(mesh_id);
          if (!base) throw std::runtime_error("The mesh was deleted while the operation was running.");
          cnori::TriangleMesh next = *base;  // vertices/normals are rewritten; the commit drops the old BVH
          cnori::apply_global_transform_to_mesh(next, mat, apply_global);
          cnori::MeshSummary summary = cnori::CloudRegistry::summarize_mesh_obj(mesh_id, next);
          const auto st = reg.commit_mesh(mesh_id, base, std::move(next));
          if (st == cnori::CommitStatus::Committed) return summary;
          if (st == cnori::CommitStatus::NotFound) throw std::runtime_error("The mesh was deleted while the operation was running.");
        }
        throw std::runtime_error(kCommitConflictMessage);
      },
      [](Napi::Env e, cnori::MeshSummary& sm) -> Napi::Value { return mesh_summary_to_js(e, sm); });
}

/// BL-124: moveMesh(meshId, mat16RowMajor, shown) -> summary of a NEW mesh: the source moved by the
/// absolute matrix from where the scene shows it. The source stays as it is, for undo.
Napi::Value MoveMesh(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[0].IsNumber()) return rejected(env, "Expected (meshId, mat16RowMajor, shown)");
  const auto src = cnori::CloudRegistry::global().get_mesh(info[0].As<Napi::Number>().Uint32Value());
  if (!src) return rejected(env, "Mesh ID not found");
  cnori::EntityTransform mat, shown;
  if (!parse_entity_transform(info, 1, mat) || !parse_entity_transform(info, 2, shown)) return env.Null();
  if (!mat) return rejected(env, "Expected a 16-element row-major matrix");
  return queue_lambda<cnori::MeshSummary>(
      env, "cnori_move_mesh",
      [src, m = *mat, shown]() {
        cnori::TriangleMesh next = cnori::moved_mesh(*src, shown, m);
        cnori::MeshSummary summary = cnori::CloudRegistry::summarize_mesh_obj(0, next);
        summary.id = cnori::CloudRegistry::global().add_mesh(std::move(next));
        return summary;
      },
      [](Napi::Env e, cnori::MeshSummary& sm) -> Napi::Value { return mesh_summary_to_js(e, sm); });
}

/// Returns V8-sandbox-safe interleaved Float32 vertex buffer (10 floats/vertex:
/// px,py,pz, nx,ny,nz, r,g,b, scalar) + Uint32 index buffer for WebGPU/WebGL2 mesh rendering.
Napi::Value GetMeshBuffers(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) return rejected(env, "Expected (meshId, scalarIndex?)");
  const uint32_t mesh_id = info[0].As<Napi::Number>().Uint32Value();
  const int sf_idx = (info.Length() >= 2 && info[1].IsNumber()) ? info[1].As<Napi::Number>().Int32Value() : -1;
  auto mesh = cnori::CloudRegistry::global().get_mesh(mesh_id);
  if (!mesh) return rejected(env, "Mesh ID not found");

  const size_t nv = mesh->vertex_count();
  const size_t ni = mesh->indices.size();
  constexpr size_t kFloatsPerVert = 10u;
  Napi::ArrayBuffer vab = Napi::ArrayBuffer::New(env, nv * kFloatsPerVert * sizeof(float));
  Napi::ArrayBuffer iab = Napi::ArrayBuffer::New(env, ni * sizeof(uint32_t));
  float* vdst = static_cast<float*>(vab.Data());
  uint32_t* idst = static_cast<uint32_t*>(iab.Data());
  BufRef vref = persist_buffer(vab);
  BufRef iref = persist_buffer(iab);

  struct MeshBufMeta {
    float smin = 0.0f;
    float smax = 1.0f;
    size_t triangles = 0;
  };
  return queue_lambda<MeshBufMeta>(
      env, "cnori_mesh_buffers",
      [mesh, sf_idx, nv, ni, vdst, idst]() {
        MeshBufMeta meta{};
        const bool has_n = mesh->has_normals();
        const bool has_c = mesh->has_rgb();
        const bool use_sf = (sf_idx >= 0 && static_cast<size_t>(sf_idx) < mesh->scalar_fields.size());
        const float* sf_ptr = use_sf ? mesh->scalar_fields[static_cast<size_t>(sf_idx)].values.data() : nullptr;
        if (use_sf) {
          meta.smin = mesh->scalar_fields[static_cast<size_t>(sf_idx)].min_val;
          meta.smax = mesh->scalar_fields[static_cast<size_t>(sf_idx)].max_val;
        } else if (mesh->bounds.valid) {
          meta.smin = mesh->bounds.min_z;
          meta.smax = mesh->bounds.max_z;
        }
        for (size_t i = 0; i < nv; ++i) {
          float* p = vdst + i * kFloatsPerVert;
          p[0] = mesh->vx[i];
          p[1] = mesh->vy[i];
          p[2] = mesh->vz[i];
          p[3] = has_n ? mesh->vnx[i] : 0.0f;
          p[4] = has_n ? mesh->vny[i] : 0.0f;
          p[5] = has_n ? mesh->vnz[i] : 1.0f;
          p[6] = has_c ? (static_cast<float>(mesh->vr[i]) * (1.0f / 255.0f)) : 0.72f;
          p[7] = has_c ? (static_cast<float>(mesh->vg[i]) * (1.0f / 255.0f)) : 0.76f;
          p[8] = has_c ? (static_cast<float>(mesh->vb[i]) * (1.0f / 255.0f)) : 0.82f;
          p[9] = sf_ptr ? sf_ptr[i] : mesh->vz[i];
        }
        if (ni > 0) std::memcpy(idst, mesh->indices.data(), ni * sizeof(uint32_t));
        meta.triangles = mesh->triangle_count();
        return meta;
      },
      [vref, iref, nv, ni](Napi::Env e, MeshBufMeta& meta) -> Napi::Value {
        Napi::Object out = Napi::Object::New(e);
        out.Set("vertices", Napi::Float32Array::New(e, nv * kFloatsPerVert, vref->Value(), 0));
        out.Set("indices", Napi::Uint32Array::New(e, ni, iref->Value(), 0));
        out.Set("vertexCount", Napi::Number::New(e, static_cast<double>(nv)));
        out.Set("triangleCount", Napi::Number::New(e, static_cast<double>(meta.triangles)));
        out.Set("scalarMin", Napi::Number::New(e, meta.smin));
        out.Set("scalarMax", Napi::Number::New(e, meta.smax));
        return out;
      });
}

class SampleMeshWorker : public JobWorker {
public:
  SampleMeshWorker(Napi::Env env, cnori::MeshVersionPtr mesh, size_t count, uint32_t seed, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), mesh_(std::move(mesh)), count_(count), seed_(seed) {}
  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    cnori::PointCloud pc = mesh_->sample_points(count_, seed_, token_.get(), &reporter);
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
    res_.ok = true;
    if (stop_before_commit(res_, token_)) return;
    const uint32_t id = cnori::CloudRegistry::global().add(std::move(pc));
    summary_ = cnori::CloudRegistry::global().summarize(id);
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Mesh sampling"));
    Napi::Object out = Napi::Object::New(env);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    out.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(out);
  }
private:
  cnori::MeshVersionPtr mesh_;
  size_t count_;
  uint32_t seed_;
  WriteOutcome res_;
  cnori::CloudSummary summary_;
  double elapsed_ms_ = 0.0;
};

Napi::Value SamplePointsOnMeshAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (meshId, sampleCount, seed?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto mesh = cnori::CloudRegistry::global().get_mesh(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!mesh) {
    deferred.Reject(Napi::Error::New(env, "Mesh ID not found").Value());
    return deferred.Promise();
  }
  // An unbounded count would throw bad_alloc inside the worker; refuse it up front.
  constexpr double kMaxSamples = 200'000'000.0;
  const double requested = info[1].As<Napi::Number>().DoubleValue();
  if (!(requested <= kMaxSamples)) {
    deferred.Reject(Napi::Error::New(env, "sampleCount must be at most 200,000,000").Value());
    return deferred.Promise();
  }
  const size_t cnt = static_cast<size_t>(std::max<double>(1.0, requested));
  const uint32_t seed = (info.Length() >= 3 && info[2].IsNumber()) ? info[2].As<Napi::Number>().Uint32Value() : 42u;
  auto* worker = new SampleMeshWorker(env, std::move(mesh), cnt, seed, deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value AlignPointPairs(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsArray()) {
    Napi::TypeError::New(env, "Expected (pairsArray, constraints?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  Napi::Array arr = info[0].As<Napi::Array>();
  std::vector<cnori::PointPairInput> pairs;
  pairs.reserve(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    if (!arr.Get(i).IsObject()) continue;
    Napi::Object po = arr.Get(i).As<Napi::Object>();
    cnori::PointPairInput p{};
    p.label = po.Has("label") ? po.Get("label").ToString().Utf8Value() : ("P" + std::to_string(i + 1));
    if (po.Has("refPt")) p.ref_pt = parse_vec3(po.Get("refPt"));
    if (po.Has("alignedPt")) p.aligned_pt = parse_vec3(po.Get("alignedPt"));
    p.enabled = po.Has("enabled") ? po.Get("enabled").ToBoolean().Value() : true;
    pairs.push_back(std::move(p));
  }
  const auto constraints = (info.Length() >= 2) ? parse_align_constraints(info[1]) : cnori::AlignConstraints{};
  const auto res = cnori::align_point_pairs(pairs, constraints);
  return align_result_to_js(env, res);
}

class AlignTargetLabelsWorker : public JobWorker {
public:
  AlignTargetLabelsWorker(
      Napi::Env env,
      cnori::CloudVersionPtr ref_targets,
      cnori::CloudVersionPtr ali_targets,
      uint32_t target_scan_id,
      cnori::CloudVersionPtr target_scan,
      cnori::AlignConstraints constraints,
      std::array<cnori::EntityTransform, 3> shown,
      Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred),
        ref_targets_(std::move(ref_targets)),
        ali_targets_(std::move(ali_targets)),
        target_scan_id_(target_scan_id),
        target_scan_(std::move(target_scan)),
        constraints_(constraints),
        shown_(shown) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    reporter.report(0.0f, "Matching target labels");
    res_ = cnori::align_by_target_labels(
        *cnori::placed_as_shown(ref_targets_, shown_[0]), *cnori::placed_as_shown(ali_targets_, shown_[1]), constraints_);
    if (!res_.ok || !target_scan_) {
      cancelled_ = token_->is_cancelled();
      return;
    }
    reporter.report(0.2f, "Applying the alignment to the scan");
    if (token_->is_cancelled()) {  // before copying and transforming the whole scan
      cancelled_ = true;
      return;
    }
    cnori::PointCloud next = *target_scan_;
    cnori::apply_global_transform_to_cloud(
        next, cnori::shown_global_matrix(shown_[2], next.global_shift, res_.transform), true);
    // Never commit after a cancel: the scan keeps its previous version.
    if (token_->is_cancelled()) {
      cancelled_ = true;
      return;
    }
    const std::string err = commit_cloud(target_scan_id_, target_scan_, std::move(next));
    if (!err.empty()) {
      res_.ok = false;
      res_.error = "Alignment computed, but applying it failed: " + err;
      return;
    }
    updated_scan_ = cnori::CloudRegistry::global().summarize(target_scan_id_);
    applied_scan_ = true;
  }
  void Resolve(Napi::Env env) override {
    if (cancelled_) return reject(env, cancelled_message("TargetID alignment"));
    if (!res_.ok) return reject(env, res_.error.empty() ? "TargetID alignment failed" : res_.error);
    Napi::Object out = align_result_to_js(env, res_);
    if (applied_scan_) {
      out.Set("updatedScan", cloud_summary_to_js(env, updated_scan_));
    }
    deferred_.Resolve(out);
  }
private:
  cnori::CloudVersionPtr ref_targets_;
  cnori::CloudVersionPtr ali_targets_;
  uint32_t target_scan_id_ = 0;
  cnori::CloudVersionPtr target_scan_;
  cnori::AlignConstraints constraints_;
  std::array<cnori::EntityTransform, 3> shown_;  // BL-086: reference targets, aligned targets, scan
  cnori::PointPairAlignResult res_;
  cnori::CloudSummary updated_scan_;
  bool applied_scan_ = false;
  bool cancelled_ = false;
};

Napi::Value AlignByTargetLabelsAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (refTargetCloudId, alignedTargetCloudId, linkedScanCloudId?, constraints?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto ref_c = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto ali_c = cnori::CloudRegistry::global().get(info[1].As<Napi::Number>().Uint32Value());
  uint32_t scan_id = 0;
  cnori::CloudVersionPtr scan_c;
  if (info.Length() >= 3 && info[2].IsNumber()) {
    scan_id = info[2].As<Napi::Number>().Uint32Value();
    if (scan_id > 0) scan_c = cnori::CloudRegistry::global().get(scan_id);
  }
  const auto constraints = (info.Length() >= 4) ? parse_align_constraints(info[3]) : cnori::AlignConstraints{};
  std::array<cnori::EntityTransform, 3> shown;
  for (size_t i = 0; i < 3; ++i) {
    if (!parse_entity_transform(info, 4 + i, shown[i])) return env.Null();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!ref_c || !ali_c) {
    deferred.Reject(Napi::Error::New(env, "Reference or aligned target cloud ID not found").Value());
    return deferred.Promise();
  }
  auto* worker = new AlignTargetLabelsWorker(
      env, std::move(ref_c), std::move(ali_c), scan_id, std::move(scan_c), constraints, shown, deferred);
  worker->Queue();
  return deferred.Promise();
}

class IcpWorker : public Napi::AsyncWorker {
public:
  IcpWorker(
      Napi::Env env,
      cnori::CloudVersionPtr ref,
      uint32_t ali_id,
      cnori::CloudVersionPtr ali,
      cnori::IcpOptions opts,
      bool apply_transform,
      std::array<cnori::EntityTransform, 2> shown,
      uint32_t job_id,
      std::shared_ptr<cnori::CancellationToken> token,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        ref_(std::move(ref)),
        ali_id_(ali_id),
        ali_(std::move(ali)),
        opts_(opts),
        apply_transform_(apply_transform),
        shown_(shown),
        job_id_(job_id),
        token_(std::move(token)),
        deferred_(deferred) {}

  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::run_icp(
        *cnori::placed_as_shown(ref_, shown_[0]), *cnori::placed_as_shown(ali_, shown_[1]), opts_, token_.get(), &reporter);
    if (stop_before_commit(res_, token_)) return;
    if (apply_transform_) {
      cnori::PointCloud next = *ali_;
      cnori::apply_global_transform_to_cloud(
          next, cnori::shown_global_matrix(shown_[1], next.global_shift, res_.transform), true);
      const std::string err = commit_cloud(ali_id_, ali_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = "ICP converged, but applying the transform failed: " + err;
        return;
      }
      updated_ = cnori::CloudRegistry::global().summarize(ali_id_);
      applied_ = true;
    }
  }

  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "ICP")).Value());
      return;
    }
    Napi::Object out = Napi::Object::New(env);
    out.Set("ok", Napi::Boolean::New(env, true));
    Napi::Array mat = Napi::Array::New(env, 16);
    for (uint32_t i = 0; i < 16; ++i) mat.Set(i, Napi::Number::New(env, res_.transform[i]));
    out.Set("transform", mat);
    out.Set("scale", Napi::Number::New(env, res_.scale));
    out.Set("finalRms", Napi::Number::New(env, res_.final_rms));
    out.Set("iterations", Napi::Number::New(env, res_.iterations));
    out.Set("matchedCount", Napi::Number::New(env, res_.matched_count));
    Napi::Array hist = Napi::Array::New(env, res_.rms_history.size());
    for (size_t i = 0; i < res_.rms_history.size(); ++i) {
      hist.Set(static_cast<uint32_t>(i), Napi::Number::New(env, res_.rms_history[i]));
    }
    out.Set("rmsHistory", hist);
    out.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    if (applied_) out.Set("cloud", cloud_summary_to_js(env, updated_));
    deferred_.Resolve(out);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr ref_;
  uint32_t ali_id_;
  cnori::CloudVersionPtr ali_;
  cnori::IcpOptions opts_;
  bool apply_transform_;
  std::array<cnori::EntityTransform, 2> shown_;  // BL-086: reference, aligned
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::IcpResult res_;
  cnori::CloudSummary updated_;
  bool applied_ = false;
};

Napi::Value RunIcpAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (refCloudId, alignedCloudId, opts?, applyTransform?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t ref_id = info[0].As<Napi::Number>().Uint32Value();
  const uint32_t ali_id = info[1].As<Napi::Number>().Uint32Value();
  cnori::IcpOptions opts{};
  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object o = info[2].As<Napi::Object>();
    if (o.Has("mode")) {
      const std::string m = o.Get("mode").ToString().Utf8Value();
      opts.mode = (m == "pointToPlane") ? cnori::IcpMode::PointToPlane : cnori::IcpMode::PointToPoint;
    }
    if (o.Has("maxIterations")) opts.max_iterations = o.Get("maxIterations").ToNumber().Uint32Value();
    if (o.Has("rmsDiffThreshold")) opts.rms_diff_threshold = o.Get("rmsDiffThreshold").ToNumber().DoubleValue();
    if (o.Has("sampleLimit")) opts.sample_limit = o.Get("sampleLimit").ToNumber().Uint32Value();
    if (o.Has("overlapRatio")) opts.overlap_ratio = o.Get("overlapRatio").ToNumber().DoubleValue();
    if (o.Has("maxCorrDistance")) opts.max_corr_distance = o.Get("maxCorrDistance").ToNumber().DoubleValue();
    if (o.Has("robustKernel")) {
      const std::string rk = o.Get("robustKernel").ToString().Utf8Value();
      if (rk == "huber") opts.robust_kernel = cnori::RobustKernel::Huber;
      else if (rk == "tukey") opts.robust_kernel = cnori::RobustKernel::Tukey;
      else opts.robust_kernel = cnori::RobustKernel::None;
    }
    if (o.Has("robustK")) opts.robust_k = o.Get("robustK").ToNumber().DoubleValue();
    opts.constraints = parse_align_constraints(o);
  }
  const bool apply_tf = (info.Length() >= 4 && info[3].IsBoolean()) ? info[3].As<Napi::Boolean>().Value() : true;
  auto ref_c = cnori::CloudRegistry::global().get(ref_id);
  auto ali_c = cnori::CloudRegistry::global().get(ali_id);
  std::array<cnori::EntityTransform, 2> shown;
  if (!parse_entity_transform(info, 4, shown[0]) || !parse_entity_transform(info, 5, shown[1])) return env.Null();
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!ref_c || !ali_c) {
    deferred.Reject(Napi::Error::New(env, "Reference or aligned cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new IcpWorker(env, std::move(ref_c), ali_id, std::move(ali_c), opts, apply_tf, shown, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class C2CWorker : public Napi::AsyncWorker {
public:
  C2CWorker(Napi::Env env, cnori::CloudVersionPtr ref, uint32_t cmp_id,
            cnori::CloudVersionPtr cmp, cnori::C2COptions opts, std::array<cnori::EntityTransform, 2> shown,
            uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), ref_(std::move(ref)), cmp_id_(cmp_id), cmp_(std::move(cmp)),
        opts_(opts), shown_(shown), job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    // The distance field is written into a private copy of the compared cloud (ADR-0002); the
    // reference is read from its own snapshot, so comparing a cloud with itself is safe too.
    auto reporter = job_reporter(job_id_);
    const auto ref = cnori::placed_as_shown(ref_, shown_[0]);
    cnori::PointCloud next = with_fields_computed_as_shown(cmp_, shown_[1], [&](cnori::PointCloud& cmp) {
      res_ = cnori::compute_c2c_distance(*ref, cmp, opts_, token_.get(), &reporter);
    });
    if (!stop_before_commit(res_, token_)) {
      const std::string err = commit_cloud(cmp_id_, cmp_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = err;
      } else {
        summary_ = cnori::CloudRegistry::global().summarize(cmp_id_);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "C2C distance")).Value());
      return;
    }
    Napi::Object out = distance_stats_to_js(env, res_);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    deferred_.Resolve(out);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr ref_;
  uint32_t cmp_id_;
  cnori::CloudVersionPtr cmp_;
  cnori::C2COptions opts_;
  std::array<cnori::EntityTransform, 2> shown_;  // BL-086: reference, compared
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::DistanceStatsResult res_;
  cnori::CloudSummary summary_;
};

Napi::Value ComputeC2CDistanceAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (refCloudId, comparedCloudId, opts?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t ref_id = info[0].As<Napi::Number>().Uint32Value();
  const uint32_t cmp_id = info[1].As<Napi::Number>().Uint32Value();
  cnori::C2COptions opts{};
  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object o = info[2].As<Napi::Object>();
    if (o.Has("localModel")) {
      const std::string lm = o.Get("localModel").ToString().Utf8Value();
      if (lm == "plane") opts.local_model = cnori::C2CLocalModel::LeastSquaresPlane;
      else if (lm == "tri2d5") opts.local_model = cnori::C2CLocalModel::Triangulation2D5;
      else if (lm == "quadric") opts.local_model = cnori::C2CLocalModel::Quadric;
      else opts.local_model = cnori::C2CLocalModel::None;
    }
    if (o.Has("kNeighbors")) opts.k_neighbors = o.Get("kNeighbors").ToNumber().Uint32Value();
    if (o.Has("maxDistance")) opts.max_distance = o.Get("maxDistance").ToNumber().FloatValue();
    if (o.Has("splitXyz")) opts.split_xyz = o.Get("splitXyz").ToBoolean().Value();
  }
  auto ref_c = cnori::CloudRegistry::global().get(ref_id);
  auto cmp_c = cnori::CloudRegistry::global().get(cmp_id);
  std::array<cnori::EntityTransform, 2> shown;
  if (!parse_entity_transform(info, 3, shown[0]) || !parse_entity_transform(info, 4, shown[1])) return env.Null();
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!ref_c || !cmp_c) {
    deferred.Reject(Napi::Error::New(env, "Reference or compared cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new C2CWorker(env, std::move(ref_c), cmp_id, std::move(cmp_c), opts, shown, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class C2MWorker : public Napi::AsyncWorker {
public:
  C2MWorker(Napi::Env env, uint32_t mesh_id, cnori::MeshVersionPtr mesh,
            uint32_t cmp_id, cnori::CloudVersionPtr cmp, cnori::C2MOptions opts,
            std::array<cnori::EntityTransform, 2> shown,
            uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), mesh_id_(mesh_id), mesh_(std::move(mesh)), cmp_id_(cmp_id),
        cmp_(std::move(cmp)), opts_(opts), shown_(shown), job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    // Mesh and BVH come as one consistent pair: the BVH is always built for exactly that version.
    auto reporter = job_reporter(job_id_);
    reporter.report(0.0f, "Building mesh BVH");
    cnori::CloudRegistry::MeshWithBvh mb;
    if (shown_[0]) {
      auto mesh = std::make_shared<cnori::TriangleMesh>(*mesh_);
      cnori::apply_global_transform_to_mesh(*mesh, cnori::shown_global_matrix(shown_[0], mesh->global_shift), true);
      auto bvh = std::make_shared<cnori::MeshBvh>();
      bvh->build(*mesh, token_.get());
      mb.mesh = std::move(mesh);
      mb.bvh = std::move(bvh);
    } else {
      mb = cnori::CloudRegistry::global().get_mesh_with_bvh(mesh_id_, token_.get());
    }
    if (token_->is_cancelled()) {
      res_.cancelled = true;
      return;
    }
    if (!mb.mesh || !mb.bvh) {
      res_.error = mb.mesh ? "Failed to build SAH BVH for mesh" : "Mesh ID not found";
      return;
    }
    cnori::ProgressReporter dist_progress = cnori::sub_progress(&reporter, 0.2f, 1.0f);
    cnori::PointCloud next = with_fields_computed_as_shown(cmp_, shown_[1], [&](cnori::PointCloud& cmp) {
      res_ = cnori::compute_c2m_distance(*mb.mesh, *mb.bvh, cmp, opts_, token_.get(), &dist_progress);
    });
    if (!stop_before_commit(res_, token_)) {
      const std::string err = commit_cloud(cmp_id_, cmp_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = err;
      } else {
        summary_ = cnori::CloudRegistry::global().summarize(cmp_id_);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "C2M distance")).Value());
      return;
    }
    Napi::Object out = distance_stats_to_js(env, res_);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    deferred_.Resolve(out);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  uint32_t mesh_id_;
  cnori::MeshVersionPtr mesh_;
  uint32_t cmp_id_;
  cnori::CloudVersionPtr cmp_;
  cnori::C2MOptions opts_;
  std::array<cnori::EntityTransform, 2> shown_;  // BL-086: mesh, compared
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::DistanceStatsResult res_;
  cnori::CloudSummary summary_;
};

Napi::Value ComputeC2MDistanceAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (meshId, comparedCloudId, opts?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t mesh_id = info[0].As<Napi::Number>().Uint32Value();
  const uint32_t cmp_id = info[1].As<Napi::Number>().Uint32Value();
  cnori::C2MOptions opts{};
  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object o = info[2].As<Napi::Object>();
    if (o.Has("signedDistance")) opts.signed_distance = o.Get("signedDistance").ToBoolean().Value();
    if (o.Has("maxDistance")) opts.max_distance = o.Get("maxDistance").ToNumber().FloatValue();
    if (o.Has("flipNormals")) opts.flip_normals = o.Get("flipNormals").ToBoolean().Value();
  }
  auto mesh = cnori::CloudRegistry::global().get_mesh(mesh_id);
  auto cmp = cnori::CloudRegistry::global().get(cmp_id);
  std::array<cnori::EntityTransform, 2> shown;
  if (!parse_entity_transform(info, 3, shown[0]) || !parse_entity_transform(info, 4, shown[1])) return env.Null();
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!mesh || !cmp) {
    deferred.Reject(Napi::Error::New(env, "Mesh ID or compared cloud ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new C2MWorker(env, mesh_id, std::move(mesh), cmp_id, std::move(cmp), opts, shown, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class M3C2Worker : public Napi::AsyncWorker {
public:
  M3C2Worker(Napi::Env env, uint32_t c1_id, cnori::CloudVersionPtr c1,
             cnori::CloudVersionPtr c2, cnori::M3C2Options opts, std::array<cnori::EntityTransform, 2> shown,
             uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), c1_id_(c1_id), c1_(std::move(c1)), c2_(std::move(c2)),
        opts_(opts), shown_(shown), job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    const auto c2 = cnori::placed_as_shown(c2_, shown_[1]);
    cnori::PointCloud next = with_fields_computed_as_shown(c1_, shown_[0], [&](cnori::PointCloud& c1) {
      res_ = cnori::compute_m3c2_distance(c1, *c2, opts_, token_.get(), &reporter);
    });
    if (!stop_before_commit(res_, token_)) {
      const std::string err = commit_cloud(c1_id_, c1_, std::move(next));
      if (!err.empty()) {
        res_.ok = false;
        res_.error = err;
      } else {
        summary_ = cnori::CloudRegistry::global().summarize(c1_id_);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "M3C2")).Value());
      return;
    }
    Napi::Object out = distance_stats_to_js(env, res_);
    out.Set("cloud", cloud_summary_to_js(env, summary_));
    deferred_.Resolve(out);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  uint32_t c1_id_;
  cnori::CloudVersionPtr c1_;
  cnori::CloudVersionPtr c2_;
  cnori::M3C2Options opts_;
  std::array<cnori::EntityTransform, 2> shown_;  // BL-086: cloud 1, cloud 2
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::DistanceStatsResult res_;
  cnori::CloudSummary summary_;
};

Napi::Value ComputeM3C2DistanceAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloud1Id, cloud2Id, opts?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  const uint32_t c1_id = info[0].As<Napi::Number>().Uint32Value();
  const uint32_t c2_id = info[1].As<Napi::Number>().Uint32Value();
  cnori::M3C2Options opts{};
  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object o = info[2].As<Napi::Object>();
    if (o.Has("normalScale")) opts.normal_scale = o.Get("normalScale").ToNumber().FloatValue();
    if (o.Has("projScale")) opts.proj_scale = o.Get("projScale").ToNumber().FloatValue();
    if (o.Has("maxDepth")) opts.max_depth = o.Get("maxDepth").ToNumber().FloatValue();
    if (o.Has("registrationError")) opts.registration_error = o.Get("registrationError").ToNumber().FloatValue();
    if (o.Has("useCloud1Normals")) opts.use_cloud1_normals = o.Get("useCloud1Normals").ToBoolean().Value();
    if (o.Has("minPointsPerCloud")) opts.min_points_per_cloud = o.Get("minPointsPerCloud").ToNumber().Uint32Value();
  }
  auto c1 = cnori::CloudRegistry::global().get(c1_id);
  auto c2 = cnori::CloudRegistry::global().get(c2_id);
  std::array<cnori::EntityTransform, 2> shown;
  if (!parse_entity_transform(info, 3, shown[0]) || !parse_entity_transform(info, 4, shown[1])) return env.Null();
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!c1 || !c2) {
    deferred.Reject(Napi::Error::New(env, "Cloud 1 or Cloud 2 ID not found").Value());
    return deferred.Promise();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new M3C2Worker(env, c1_id, std::move(c1), std::move(c2), opts, shown, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

// -----------------------------------------------------------------------------
// Phase 7 Native Operations: E57/PCD/DXF/SHP, CSF, 2.5D Rasterize/GeoTIFF/Contours,
// 2.5D Volume, 2.5D Delaunay, Screened Poisson, RANSAC, 3D Facets, Virtual Broom,
// and Label Connected Surfaces
// -----------------------------------------------------------------------------

cnori::RasterStat parse_raster_stat(const std::string& s) {
  if (s == "min") return cnori::RasterStat::Min;
  if (s == "max") return cnori::RasterStat::Max;
  if (s == "median") return cnori::RasterStat::Median;
  if (s == "stdDev") return cnori::RasterStat::StdDev;
  return cnori::RasterStat::Mean;
}

cnori::EmptyCellFill parse_empty_fill(const std::string& s) {
  if (s == "leaveEmpty") return cnori::EmptyCellFill::LeaveEmpty;
  if (s == "minHeight") return cnori::EmptyCellFill::MinHeight;
  if (s == "maxHeight") return cnori::EmptyCellFill::MaxHeight;
  if (s == "kriging") return cnori::EmptyCellFill::KrigingIDW;
  return cnori::EmptyCellFill::LinearInterpolate;
}

class SaveE57MultiWorker : public JobWorker {
public:
  SaveE57MultiWorker(Napi::Env env, std::vector<cnori::CloudVersionPtr> clouds, std::string path,
                     Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), clouds_(std::move(clouds)), path_(std::move(path)) {}
  void Execute() override {
    const double t0 = cnori::now_seconds();
    std::vector<const cnori::PointCloud*> ptrs;
    ptrs.reserve(clouds_.size());
    for (const auto& c : clouds_) ptrs.push_back(c.get());
    auto reporter = job_reporter(job_id_);
    res_ = run_write(token_, &reporter, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      return cnori::save_e57_multi(ptrs, path_, err, c, r);
    });
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "E57 multi-scan save"));
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(o);
  }
private:
  std::vector<cnori::CloudVersionPtr> clouds_;
  std::string path_;
  WriteOutcome res_;
  double elapsed_ms_ = 0.0;
};

Napi::Value SaveE57MultiAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsArray() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Expected (cloudIds[], filePath)").ThrowAsJavaScriptException();
    return env.Null();
  }
  Napi::Array ids = info[0].As<Napi::Array>();
  std::vector<cnori::CloudVersionPtr> clouds;
  for (uint32_t i = 0; i < ids.Length(); ++i) {
    auto c = cnori::CloudRegistry::global().get(ids.Get(i).ToNumber().Uint32Value());
    if (c) clouds.push_back(std::move(c));
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  if (clouds.empty()) {
    deferred.Reject(Napi::Error::New(env, "No valid cloud IDs supplied for E57 export").Value());
    return deferred.Promise();
  }
  auto* worker = new SaveE57MultiWorker(env, std::move(clouds), info[1].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

/// Sets `localBounds`, `vertices` and `lineIndices` on `o`.
void set_line_geometry(Napi::Env env, Napi::Object& o, const cnori::PolylineGpuBuffers& g) {
  Napi::Object b = Napi::Object::New(env);
  b.Set("valid", Napi::Boolean::New(env, g.bounds_valid));
  b.Set("minX", Napi::Number::New(env, g.bounds_min[0]));
  b.Set("minY", Napi::Number::New(env, g.bounds_min[1]));
  b.Set("minZ", Napi::Number::New(env, g.bounds_min[2]));
  b.Set("maxX", Napi::Number::New(env, g.bounds_max[0]));
  b.Set("maxY", Napi::Number::New(env, g.bounds_max[1]));
  b.Set("maxZ", Napi::Number::New(env, g.bounds_max[2]));
  o.Set("localBounds", b);
  // In-sandbox buffers (Electron forbids external ones), filled with one copy each.
  const size_t vbytes = g.vertices.size() * sizeof(float);
  Napi::ArrayBuffer vab = Napi::ArrayBuffer::New(env, vbytes);
  if (vbytes > 0) std::memcpy(vab.Data(), g.vertices.data(), vbytes);
  o.Set("vertices", Napi::Float32Array::New(env, g.vertices.size(), vab, 0));
  const size_t ibytes = g.line_indices.size() * sizeof(uint32_t);
  Napi::ArrayBuffer iab = Napi::ArrayBuffer::New(env, ibytes);
  if (ibytes > 0) std::memcpy(iab.Data(), g.line_indices.data(), ibytes);
  o.Set("lineIndices", Napi::Uint32Array::New(env, g.line_indices.size(), iab, 0));
}

class LoadVectorWorker : public JobWorker {
public:
  LoadVectorWorker(Napi::Env env, std::string path, std::optional<std::array<double, 3>> shift,
                   Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), path_(std::move(path)), shift_(shift) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::load_vector_polylines(path_, token_.get(), &reporter);
    if (stop_before_commit(res_, token_)) return;
    // H-34: GPU-ready line geometry, built here (worker thread), copied once into V8 buffers.
    gpu_ = cnori::pack_polylines_for_gpu(res_.polylines, shift_ ? &*shift_ : nullptr);
    if (!gpu_.ok) {
      res_.ok = false;
      res_.error = gpu_.error;
    }
    res_.polylines.clear();
    res_.polylines.shrink_to_fit();
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Vector load"));
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("crsWkt", Napi::String::New(env, res_.crs_wkt));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    o.Set("polylineCount", Napi::Number::New(env, static_cast<double>(gpu_.polyline_count)));
    o.Set("vertexCount", Napi::Number::New(env, static_cast<double>(gpu_.vertices.size() / 10)));
    Napi::Array sh = Napi::Array::New(env, 3);
    for (uint32_t a = 0; a < 3; ++a) sh.Set(a, Napi::Number::New(env, gpu_.global_shift[a]));
    o.Set("globalShift", sh);
    Napi::Array layers = Napi::Array::New(env, gpu_.layers.size());
    for (size_t i = 0; i < gpu_.layers.size(); ++i) layers.Set(static_cast<uint32_t>(i), Napi::String::New(env, gpu_.layers[i]));
    o.Set("layers", layers);
    set_line_geometry(env, o, gpu_);
    deferred_.Resolve(o);
  }
private:
  std::string path_;
  std::optional<std::array<double, 3>> shift_;
  cnori::VectorLoadResult res_;
  cnori::PolylineGpuBuffers gpu_;
};

/// loadVectorPolylinesAsync(path, { globalShift?: [x, y, z] }?) -> packed line geometry (H-34).
Napi::Value LoadVectorPolylinesAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath").ThrowAsJavaScriptException();
    return env.Null();
  }
  std::optional<std::array<double, 3>> shift;
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("globalShift") && o.Get("globalShift").IsArray()) {
      Napi::Array a = o.Get("globalShift").As<Napi::Array>();
      if (a.Length() != 3) {
        Napi::TypeError::New(env, "globalShift must have 3 numbers").ThrowAsJavaScriptException();
        return env.Null();
      }
      std::array<double, 3> v{};
      for (uint32_t i = 0; i < 3; ++i) {
        const Napi::Value e = a.Get(i);
        if (!e.IsNumber() || !std::isfinite(e.As<Napi::Number>().DoubleValue())) {
          Napi::TypeError::New(env, "globalShift must have 3 finite numbers").ThrowAsJavaScriptException();
          return env.Null();
        }
        v[i] = e.As<Napi::Number>().DoubleValue();
      }
      shift = v;
    }
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new LoadVectorWorker(env, info[0].As<Napi::String>().Utf8Value(), shift, deferred);
  worker->Queue();
  return deferred.Promise();
}

/// BL-121: writes a polyline item's geometry as a project asset. The arrays stay referenced (not
/// copied) while the worker reads them; in the native host nothing else holds them.
class SaveLineGeometryWorker : public JobWorker {
public:
  SaveLineGeometryWorker(Napi::Env env, Napi::Float32Array vertices, Napi::Uint32Array indices, std::string path,
                         Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), vertices_(vertices.Data(), vertices.ElementLength()),
        indices_(indices.Data(), indices.ElementLength()), path_(std::move(path)),
        vertices_ref_(Napi::Persistent(vertices.As<Napi::Object>())),
        indices_ref_(Napi::Persistent(indices.As<Napi::Object>())) {}
  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    res_ = run_write(token_, &reporter, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      return cnori::save_line_geometry(vertices_, indices_, path_, err, c, r);
    });
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Saving polylines"));
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(o);
  }
private:
  std::span<const float> vertices_;
  std::span<const uint32_t> indices_;
  std::string path_;
  Napi::ObjectReference vertices_ref_, indices_ref_;
  WriteOutcome res_;
  double elapsed_ms_ = 0.0;
};

/// saveLineGeometryAsync(vertices: Float32Array, lineIndices: Uint32Array, path)
Napi::Value SaveLineGeometryAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const auto is_array = [&](size_t i, napi_typedarray_type type) {
    return info.Length() > i && info[i].IsTypedArray() && info[i].As<Napi::TypedArray>().TypedArrayType() == type;
  };
  if (!is_array(0, napi_float32_array) || !is_array(1, napi_uint32_array) || info.Length() < 3 || !info[2].IsString()) {
    Napi::TypeError::New(env, "Expected (vertices: Float32Array, lineIndices: Uint32Array, filePath)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new SaveLineGeometryWorker(env, info[0].As<Napi::Float32Array>(), info[1].As<Napi::Uint32Array>(),
                                            info[2].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

class LoadLineGeometryWorker : public JobWorker {
public:
  LoadLineGeometryWorker(Napi::Env env, std::string path, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), path_(std::move(path)) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::load_line_geometry(path_, token_.get(), &reporter);
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Loading polylines"));
    Napi::Object o = Napi::Object::New(env);
    set_line_geometry(env, o, res_.geometry);
    deferred_.Resolve(o);
  }
private:
  std::string path_;
  cnori::LineGeometryResult res_;
};

/// loadLineGeometryAsync(path) -> { vertices, lineIndices, localBounds }
Napi::Value LoadLineGeometryAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Expected filePath").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto deferred = Napi::Promise::Deferred::New(env);
  auto* worker = new LoadLineGeometryWorker(env, info[0].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

class CsfWorker : public Napi::AsyncWorker {
public:
  CsfWorker(Napi::Env env, cnori::CloudVersionPtr cloud, cnori::CsfParams params,
            uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), params_(params),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::run_csf(*cloud_, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const uint32_t gid = cnori::CloudRegistry::global().add(std::move(res_.ground_cloud));
      ground_sum_ = cnori::CloudRegistry::global().summarize(gid);
      const uint32_t oid = cnori::CloudRegistry::global().add(std::move(res_.off_ground_cloud));
      off_sum_ = cnori::CloudRegistry::global().summarize(oid);
      if (res_.has_cloth_mesh) {
        const uint32_t mid = cnori::CloudRegistry::global().add_mesh(std::move(res_.cloth_mesh));
        cloth_mesh_sum_ = cnori::CloudRegistry::global().summarize_mesh(mid);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "CSF")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("groundCloud", cloud_summary_to_js(env, ground_sum_));
    o.Set("offGroundCloud", cloud_summary_to_js(env, off_sum_));
    if (res_.has_cloth_mesh) o.Set("clothMesh", mesh_summary_to_js(env, cloth_mesh_sum_));
    o.Set("groundCount", Napi::Number::New(env, static_cast<double>(res_.ground_count)));
    o.Set("offGroundCount", Napi::Number::New(env, static_cast<double>(res_.off_ground_count)));
    o.Set("clothCols", Napi::Number::New(env, res_.cloth_cols));
    o.Set("clothRows", Napi::Number::New(env, res_.cloth_rows));
    o.Set("iterationsRun", Napi::Number::New(env, res_.iterations_run));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  cnori::CsfParams params_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::CsfResult res_;
  cnori::CloudSummary ground_sum_, off_sum_;
  cnori::MeshSummary cloth_mesh_sum_;
};

Napi::Value RunCsfAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::CsfParams params{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("preset")) {
      const std::string p = o.Get("preset").ToString().Utf8Value();
      if (p == "steepSlope") params.preset = cnori::CsfScenePreset::SteepSlope;
      else if (p == "flat") params.preset = cnori::CsfScenePreset::Flat;
      else params.preset = cnori::CsfScenePreset::Relief;
    }
    if (o.Has("clothResolution")) params.cloth_resolution = o.Get("clothResolution").ToNumber().FloatValue();
    if (o.Has("rigidness")) params.rigidness = o.Get("rigidness").ToNumber().Int32Value();
    if (o.Has("timeStep")) params.time_step = o.Get("timeStep").ToNumber().FloatValue();
    if (o.Has("maxIterations")) params.max_iterations = o.Get("maxIterations").ToNumber().Int32Value();
    if (o.Has("classThreshold")) params.class_threshold = o.Get("classThreshold").ToNumber().FloatValue();
    if (o.Has("slopeSmooth")) {
      params.slope_smooth = o.Get("slopeSmooth").ToBoolean().Value();
      params.override_slope_smooth = true;
    }
    if (o.Has("generateClothMesh")) params.generate_cloth_mesh = o.Get("generateClothMesh").ToBoolean().Value();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new CsfWorker(env, std::move(cloud), params, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class RasterizeWorker : public Napi::AsyncWorker {
public:
  RasterizeWorker(Napi::Env env, cnori::CloudVersionPtr cloud, cnori::RasterizeParams params,
                  cnori::EntityTransform shown, uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), params_(params), shown_(shown),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    // BL-125: the raster, its cloud and mesh, and later GeoTIFF / contour files lie where the scene shows the cloud.
    const auto placed = cnori::placed_as_shown(cloud_, shown_);
    res_ = cnori::rasterize_cloud(*placed, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      width_ = res_.grid.width;
      height_ = res_.grid.height;
      grid_step_ = res_.grid.grid_step;
      // H-32: absolute heights (the UI shows them and takes absolute contour elevations).
      min_h_ = static_cast<double>(res_.grid.min_height) + res_.grid.height_shift;
      max_h_ = static_cast<double>(res_.grid.max_height) + res_.grid.height_shift;
      valid_cells_ = res_.grid.valid_cells;
      hillshade_rgba_ = res_.grid.hillshade_rgba;
      contour_count_ = res_.contours.size();
      raster_id_ = cnori::CloudRegistry::global().add_raster(std::move(res_.grid));
      if (res_.has_cloud) {
        const uint32_t cid = cnori::CloudRegistry::global().add(std::move(res_.raster_cloud));
        cloud_sum_ = cnori::CloudRegistry::global().summarize(cid);
      }
      if (res_.has_mesh) {
        const uint32_t mid = cnori::CloudRegistry::global().add_mesh(std::move(res_.raster_mesh));
        mesh_sum_ = cnori::CloudRegistry::global().summarize_mesh(mid);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Rasterize")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("rasterId", Napi::Number::New(env, raster_id_));
    o.Set("width", Napi::Number::New(env, width_));
    o.Set("height", Napi::Number::New(env, height_));
    o.Set("gridStep", Napi::Number::New(env, grid_step_));
    o.Set("minHeight", Napi::Number::New(env, min_h_));
    o.Set("maxHeight", Napi::Number::New(env, max_h_));
    o.Set("validCells", Napi::Number::New(env, static_cast<double>(valid_cells_)));
    o.Set("contourCount", Napi::Number::New(env, static_cast<double>(contour_count_)));
    o.Set("contourLevelsSkipped", Napi::Number::New(env, static_cast<double>(res_.contour_levels_skipped)));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    if (!hillshade_rgba_.empty()) {
      auto ab = Napi::ArrayBuffer::New(env, hillshade_rgba_.size());
      std::memcpy(ab.Data(), hillshade_rgba_.data(), hillshade_rgba_.size());
      o.Set("hillshadeRgba", Napi::Uint8Array::New(env, hillshade_rgba_.size(), ab, 0));
    }
    if (res_.has_cloud) o.Set("rasterCloud", cloud_summary_to_js(env, cloud_sum_));
    if (res_.has_mesh) o.Set("rasterMesh", mesh_summary_to_js(env, mesh_sum_));
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  cnori::RasterizeParams params_;
  cnori::EntityTransform shown_;  // BL-125
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::RasterizeResult res_;
  uint32_t raster_id_ = 0, width_ = 0, height_ = 0;
  float grid_step_ = 0.0f;
  double min_h_ = 0.0, max_h_ = 0.0;  // absolute (H-32)
  size_t valid_cells_ = 0, contour_count_ = 0;
  std::vector<uint8_t> hillshade_rgba_;
  cnori::CloudSummary cloud_sum_;
  cnori::MeshSummary mesh_sum_;
};

Napi::Value RasterizeCloudAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?, transform?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::RasterizeParams params{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("gridStep")) params.grid_step = o.Get("gridStep").ToNumber().FloatValue();
    if (o.Has("projectionAxis")) params.projection_axis = o.Get("projectionAxis").ToNumber().Int32Value();
    if (o.Has("heightStat")) params.height_stat = parse_raster_stat(o.Get("heightStat").ToString().Utf8Value());
    if (o.Has("emptyFill")) params.empty_fill = parse_empty_fill(o.Get("emptyFill").ToString().Utf8Value());
    if (o.Has("scalarFieldName")) params.scalar_field_name = o.Get("scalarFieldName").ToString().Utf8Value();
    if (o.Has("generateCloud")) params.generate_cloud = o.Get("generateCloud").ToBoolean().Value();
    if (o.Has("generateMesh")) params.generate_mesh = o.Get("generateMesh").ToBoolean().Value();
    if (o.Has("generateHillshade")) params.generate_hillshade = o.Get("generateHillshade").ToBoolean().Value();
    if (o.Has("hillshadeAzimuthDeg")) params.hillshade_azimuth_deg = o.Get("hillshadeAzimuthDeg").ToNumber().FloatValue();
    if (o.Has("hillshadeAltitudeDeg")) params.hillshade_altitude_deg = o.Get("hillshadeAltitudeDeg").ToNumber().FloatValue();
    if (o.Has("contourInterval")) params.contour_interval = o.Get("contourInterval").ToNumber().DoubleValue();
    if (o.Has("contourStart") && o.Get("contourStart").IsNumber()) params.contour_start = o.Get("contourStart").ToNumber().DoubleValue();
  }
  cnori::EntityTransform shown;
  if (!parse_entity_transform(info, 2, shown)) return env.Null();
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new RasterizeWorker(env, std::move(cloud), params, shown, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class ExportGeoTiffWorker : public JobWorker {
public:
  ExportGeoTiffWorker(Napi::Env env, cnori::RasterPtr grid, std::string path,
                      bool hillshade_rgb, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), grid_(std::move(grid)), path_(std::move(path)), hillshade_rgb_(hillshade_rgb) {}
  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    res_ = run_write(token_, &reporter, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      return cnori::save_geotiff(*grid_, path_, hillshade_rgb_, err, c, r);
    });
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "GeoTIFF export"));
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(o);
  }
private:
  cnori::RasterPtr grid_;
  std::string path_;
  bool hillshade_rgb_;
  WriteOutcome res_;
  double elapsed_ms_ = 0.0;
};

Napi::Value ExportGeoTiffAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Expected (rasterId, filePath, exportHillshadeRgb?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto grid = cnori::CloudRegistry::global().get_raster(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!grid) {
    deferred.Reject(Napi::Error::New(env, "Raster ID not found").Value());
    return deferred.Promise();
  }
  const bool hs = (info.Length() >= 3 && info[2].IsBoolean()) ? info[2].As<Napi::Boolean>().Value() : false;
  auto* worker = new ExportGeoTiffWorker(env, std::move(grid), info[1].As<Napi::String>().Utf8Value(), hs, deferred);
  worker->Queue();
  return deferred.Promise();
}

class ExportContoursWorker : public JobWorker {
public:
  ExportContoursWorker(Napi::Env env, cnori::RasterPtr grid, double interval,
                       double start_elev, std::string path, Napi::Promise::Deferred deferred)
      : JobWorker(env, deferred), grid_(std::move(grid)), interval_(interval),
        start_elev_(start_elev), path_(std::move(path)) {}
  void Execute() override {
    const double t0 = cnori::now_seconds();
    auto reporter = job_reporter(job_id_);
    auto extract_progress = cnori::sub_progress(&reporter, 0.0f, 0.5f);
    auto polylines = cnori::extract_contours(*grid_, interval_, start_elev_, token_.get(), &extract_progress,
                                             &levels_skipped_);
    if (token_->is_cancelled()) {
      res_.cancelled = true;
      elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
      return;
    }
    count_ = polylines.size();
    auto write_progress = cnori::sub_progress(&reporter, 0.5f, 1.0f);
    res_ = run_write(token_, &write_progress, [&](std::string* err, const cnori::CancellationToken* c, cnori::ProgressReporter* r) {
      return cnori::save_vector_polylines(polylines, path_, grid_->crs_wkt, err, c, r);
    });
    elapsed_ms_ = (cnori::now_seconds() - t0) * 1000.0;
  }
  void Resolve(Napi::Env env) override {
    if (!res_.ok) return reject(env, failure_message(res_, "Contour export"));
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("contourCount", Napi::Number::New(env, static_cast<double>(count_)));
    o.Set("contourLevelsSkipped", Napi::Number::New(env, static_cast<double>(levels_skipped_)));
    o.Set("elapsedMs", Napi::Number::New(env, elapsed_ms_));
    deferred_.Resolve(o);
  }
private:
  cnori::RasterPtr grid_;
  double interval_, start_elev_;  // start: absolute (H-32)
  uint64_t levels_skipped_ = 0;   // BL-033
  std::string path_;
  size_t count_ = 0;
  WriteOutcome res_;
  double elapsed_ms_ = 0.0;
};

Napi::Value ExportContoursAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[0].IsNumber() || !info[1].IsNumber() || !info[2].IsString()) {
    Napi::TypeError::New(env, "Expected (rasterId, interval, filePath, startElevation?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto grid = cnori::CloudRegistry::global().get_raster(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!grid) {
    deferred.Reject(Napi::Error::New(env, "Raster ID not found").Value());
    return deferred.Promise();
  }
  const double interval = info[1].As<Napi::Number>().DoubleValue();
  const double start_z = (info.Length() >= 4 && info[3].IsNumber())
                             ? info[3].As<Napi::Number>().DoubleValue()
                             : std::numeric_limits<double>::quiet_NaN();
  auto* worker = new ExportContoursWorker(env, std::move(grid), interval, start_z, info[2].As<Napi::String>().Utf8Value(), deferred);
  worker->Queue();
  return deferred.Promise();
}

class Volume2d5Worker : public Napi::AsyncWorker {
public:
  Volume2d5Worker(Napi::Env env, cnori::CloudVersionPtr ground,
                  cnori::CloudVersionPtr ceil_c, cnori::Volume2d5Params params,
                  std::array<cnori::EntityTransform, 2> shown,
                  uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), ground_(std::move(ground)), ceil_(std::move(ceil_c)), params_(params), shown_(shown),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    const auto ground = cnori::placed_as_shown(ground_, shown_[0]);
    const auto ceil_c = cnori::placed_as_shown(ceil_, shown_[1]);
    res_ = cnori::compute_volume_2d5(ground.get(), *ceil_c, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      raster_id_ = cnori::CloudRegistry::global().add_raster(std::move(res_.diff_grid));
      if (res_.has_diff_cloud) {
        const uint32_t cid = cnori::CloudRegistry::global().add(std::move(res_.diff_cloud));
        cloud_sum_ = cnori::CloudRegistry::global().summarize(cid);
      }
      if (res_.has_diff_mesh) {
        const uint32_t mid = cnori::CloudRegistry::global().add_mesh(std::move(res_.diff_mesh));
        mesh_sum_ = cnori::CloudRegistry::global().summarize_mesh(mid);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "2.5D volume")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("rasterId", Napi::Number::New(env, raster_id_));
    o.Set("cutVolume", Napi::Number::New(env, res_.cut_volume));
    o.Set("fillVolume", Napi::Number::New(env, res_.fill_volume));
    o.Set("netVolume", Napi::Number::New(env, res_.net_volume));
    o.Set("matchedArea", Napi::Number::New(env, res_.matched_area));
    o.Set("gridWidth", Napi::Number::New(env, res_.grid_width));
    o.Set("gridHeight", Napi::Number::New(env, res_.grid_height));
    o.Set("validCells", Napi::Number::New(env, static_cast<double>(res_.valid_cells)));
    o.Set("minDiff", Napi::Number::New(env, res_.min_diff));
    o.Set("maxDiff", Napi::Number::New(env, res_.max_diff));
    o.Set("meanDiff", Napi::Number::New(env, res_.mean_diff));
    o.Set("report", Napi::String::New(env, res_.report));
    if (res_.has_diff_cloud) o.Set("diffCloud", cloud_summary_to_js(env, cloud_sum_));
    if (res_.has_diff_mesh) o.Set("diffMesh", mesh_summary_to_js(env, mesh_sum_));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr ground_, ceil_;
  cnori::Volume2d5Params params_;
  std::array<cnori::EntityTransform, 2> shown_;  // BL-086: ground, ceil
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::Volume2d5Result res_;
  uint32_t raster_id_ = 0;
  cnori::CloudSummary cloud_sum_;
  cnori::MeshSummary mesh_sum_;
};

Napi::Value ComputeVolume2d5Async(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsNumber()) {
    Napi::TypeError::New(env, "Expected (groundCloudId | null, ceilCloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  cnori::CloudVersionPtr ground;
  if (info[0].IsNumber() && info[0].As<Napi::Number>().Uint32Value() > 0) {
    ground = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  }
  auto ceil_c = cnori::CloudRegistry::global().get(info[1].As<Napi::Number>().Uint32Value());
  std::array<cnori::EntityTransform, 2> shown;
  if (!parse_entity_transform(info, 3, shown[0]) || !parse_entity_transform(info, 4, shown[1])) return env.Null();
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!ceil_c) {
    deferred.Reject(Napi::Error::New(env, "Ceil cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::Volume2d5Params params{};
  if (info.Length() >= 3 && info[2].IsObject()) {
    Napi::Object o = info[2].As<Napi::Object>();
    if (o.Has("gridStep")) params.grid_step = o.Get("gridStep").ToNumber().FloatValue();
    if (o.Has("groundStat")) params.ground_stat = parse_raster_stat(o.Get("groundStat").ToString().Utf8Value());
    if (o.Has("ceilStat")) params.ceil_stat = parse_raster_stat(o.Get("ceilStat").ToString().Utf8Value());
    if (o.Has("emptyFill")) params.empty_fill = parse_empty_fill(o.Get("emptyFill").ToString().Utf8Value());
    if (o.Has("useConstantPlane")) params.use_constant_plane = o.Get("useConstantPlane").ToBoolean().Value();
    if (o.Has("constantPlaneZ")) params.constant_plane_z = o.Get("constantPlaneZ").ToNumber().DoubleValue();
    if (o.Has("generateDiffCloud")) params.generate_diff_cloud = o.Get("generateDiffCloud").ToBoolean().Value();
    if (o.Has("generateDiffMesh")) params.generate_diff_mesh = o.Get("generateDiffMesh").ToBoolean().Value();
    if (o.Get("unit").IsString()) params.unit = o.Get("unit").As<Napi::String>().Utf8Value();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new Volume2d5Worker(env, std::move(ground), std::move(ceil_c), params, shown, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class ReconstructWorker : public Napi::AsyncWorker {
public:
  ReconstructWorker(Napi::Env env, cnori::CloudVersionPtr cloud, bool poisson,
                    cnori::Delaunay2d5Params d_params, cnori::ScreenedPoissonParams p_params,
                    uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), poisson_(poisson),
        d_params_(d_params), p_params_(p_params), job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = poisson_ ? cnori::reconstruct_screened_poisson(*cloud_, p_params_, token_.get(), &reporter)
                    : cnori::reconstruct_delaunay_2d5(*cloud_, d_params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const uint32_t mid = cnori::CloudRegistry::global().add_mesh(std::move(res_.mesh));
      mesh_sum_ = cnori::CloudRegistry::global().summarize_mesh(mid);
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Reconstruction")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("mesh", mesh_summary_to_js(env, mesh_sum_));
    o.Set("trimmedTriangles", Napi::Number::New(env, static_cast<double>(res_.trimmed_triangles)));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  bool poisson_;
  cnori::Delaunay2d5Params d_params_;
  cnori::ScreenedPoissonParams p_params_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::ReconstructionResult res_;
  cnori::MeshSummary mesh_sum_;
};

Napi::Value ReconstructDelaunayAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::Delaunay2d5Params dp{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("useBestFitPlane")) dp.use_best_fit_plane = o.Get("useBestFitPlane").ToBoolean().Value();
    if (o.Has("maxEdgeLength")) dp.max_edge_length = o.Get("maxEdgeLength").ToNumber().FloatValue();
    if (o.Has("xyWeldEpsilon")) dp.xy_weld_epsilon = o.Get("xyWeldEpsilon").ToNumber().FloatValue();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new ReconstructWorker(env, std::move(cloud), false, dp, {}, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

Napi::Value ReconstructPoissonAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::ScreenedPoissonParams pp{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("octreeDepth")) pp.octree_depth = o.Get("octreeDepth").ToNumber().Int32Value();
    if (o.Has("pointWeight")) pp.point_weight = o.Get("pointWeight").ToNumber().FloatValue();
    if (o.Has("samplesPerNode")) pp.samples_per_node = o.Get("samplesPerNode").ToNumber().FloatValue();
    if (o.Has("densityTrimQuantile")) pp.density_trim_quantile = o.Get("densityTrimQuantile").ToNumber().FloatValue();
    if (o.Has("autoEstimateNormals")) pp.auto_estimate_normals = o.Get("autoEstimateNormals").ToBoolean().Value();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new ReconstructWorker(env, std::move(cloud), true, {}, pp, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class RansacWorker : public Napi::AsyncWorker {
public:
  RansacWorker(Napi::Env env, cnori::CloudVersionPtr cloud, cnori::RansacParams params,
               uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), params_(params),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::detect_ransac_primitives(*cloud_, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const uint32_t lid = cnori::CloudRegistry::global().add(std::move(res_.labeled_cloud));
      labeled_sum_ = cnori::CloudRegistry::global().summarize(lid);
      for (auto& m : res_.primitive_meshes) {
        const uint32_t mid = cnori::CloudRegistry::global().add_mesh(std::move(m));
        mesh_sums_.push_back(cnori::CloudRegistry::global().summarize_mesh(mid));
      }
      for (auto& sc : res_.subset_clouds) {
        const uint32_t sid = cnori::CloudRegistry::global().add(std::move(sc));
        subset_sums_.push_back(cnori::CloudRegistry::global().summarize(sid));
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "RANSAC")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("labeledCloud", cloud_summary_to_js(env, labeled_sum_));
    o.Set("assignedPoints", Napi::Number::New(env, static_cast<double>(res_.assigned_points)));
    o.Set("unassignedPoints", Napi::Number::New(env, static_cast<double>(res_.unassigned_points)));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));

    Napi::Array prims = Napi::Array::New(env, res_.primitives.size());
    for (size_t i = 0; i < res_.primitives.size(); ++i) {
      const auto& p = res_.primitives[i];
      Napi::Object po = Napi::Object::New(env);
      const char* ts = "plane";
      if (p.type == cnori::PrimitiveType::Sphere) ts = "sphere";
      else if (p.type == cnori::PrimitiveType::Cylinder) ts = "cylinder";
      else if (p.type == cnori::PrimitiveType::Cone) ts = "cone";
      else if (p.type == cnori::PrimitiveType::Torus) ts = "torus";
      po.Set("type", Napi::String::New(env, ts));
      po.Set("name", Napi::String::New(env, p.name));
      po.Set("inlierCount", Napi::Number::New(env, static_cast<double>(p.inlier_count)));
      po.Set("rmsError", Napi::Number::New(env, p.rms_error));
      Napi::Array cen = Napi::Array::New(env, 3);
      Napi::Array ax = Napi::Array::New(env, 3);
      Napi::Array col = Napi::Array::New(env, 3);
      for (uint32_t k = 0; k < 3; ++k) {
        cen.Set(k, Napi::Number::New(env, p.center[k]));
        ax.Set(k, Napi::Number::New(env, p.axis[k]));
        col.Set(k, Napi::Number::New(env, p.color[k]));
      }
      po.Set("center", cen);
      po.Set("axis", ax);
      po.Set("radius", Napi::Number::New(env, p.radius));
      po.Set("minorRadius", Napi::Number::New(env, p.minor_radius));
      po.Set("halfAngleDeg", Napi::Number::New(env, p.half_angle_deg));
      po.Set("color", col);
      prims.Set(static_cast<uint32_t>(i), po);
    }
    o.Set("primitives", prims);

    Napi::Array meshes = Napi::Array::New(env, mesh_sums_.size());
    for (size_t i = 0; i < mesh_sums_.size(); ++i) meshes.Set(static_cast<uint32_t>(i), mesh_summary_to_js(env, mesh_sums_[i]));
    o.Set("primitiveMeshes", meshes);

    Napi::Array subs = Napi::Array::New(env, subset_sums_.size());
    for (size_t i = 0; i < subset_sums_.size(); ++i) subs.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, subset_sums_[i]));
    o.Set("subsetClouds", subs);
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  cnori::RansacParams params_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::RansacResult res_;
  cnori::CloudSummary labeled_sum_;
  std::vector<cnori::MeshSummary> mesh_sums_;
  std::vector<cnori::CloudSummary> subset_sums_;
};

Napi::Value DetectRansacPrimitivesAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::RansacParams p{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("detectPlanes")) p.detect_planes = o.Get("detectPlanes").ToBoolean().Value();
    if (o.Has("detectSpheres")) p.detect_spheres = o.Get("detectSpheres").ToBoolean().Value();
    if (o.Has("detectCylinders")) p.detect_cylinders = o.Get("detectCylinders").ToBoolean().Value();
    if (o.Has("detectCones")) p.detect_cones = o.Get("detectCones").ToBoolean().Value();
    if (o.Has("detectTori")) p.detect_tori = o.Get("detectTori").ToBoolean().Value();
    if (o.Has("epsilon")) p.epsilon = o.Get("epsilon").ToNumber().FloatValue();
    if (o.Has("bitmapEpsilon")) p.bitmap_epsilon = o.Get("bitmapEpsilon").ToNumber().FloatValue();
    if (o.Has("normalThresholdDeg")) p.normal_threshold_deg = o.Get("normalThresholdDeg").ToNumber().FloatValue();
    if (o.Has("minSupportPoints")) p.min_support_points = static_cast<size_t>(o.Get("minSupportPoints").ToNumber().Int64Value());
    if (o.Has("maxPrimitives")) p.max_primitives = static_cast<size_t>(o.Get("maxPrimitives").ToNumber().Int64Value());
    if (o.Has("spawnPrimitiveMeshes")) p.spawn_primitive_meshes = o.Get("spawnPrimitiveMeshes").ToBoolean().Value();
    if (o.Has("splitPointSubsets")) p.split_point_subsets = o.Get("splitPointSubsets").ToBoolean().Value();
    if (o.Has("seed")) p.seed = o.Get("seed").ToNumber().Uint32Value();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new RansacWorker(env, std::move(cloud), p, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class FacetsWorker : public Napi::AsyncWorker {
public:
  FacetsWorker(Napi::Env env, cnori::CloudVersionPtr cloud, cnori::FacetsParams params,
               uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), params_(params),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::extract_facets(*cloud_, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const uint32_t lid = cnori::CloudRegistry::global().add(std::move(res_.labeled_cloud));
      labeled_sum_ = cnori::CloudRegistry::global().summarize(lid);
      if (res_.has_mesh) {
        const uint32_t mid = cnori::CloudRegistry::global().add_mesh(std::move(res_.facets_mesh));
        mesh_sum_ = cnori::CloudRegistry::global().summarize_mesh(mid);
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Facets")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("labeledCloud", cloud_summary_to_js(env, labeled_sum_));
    if (res_.has_mesh) o.Set("facetsMesh", mesh_summary_to_js(env, mesh_sum_));
    o.Set("csvReport", Napi::String::New(env, res_.csv_report));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    Napi::Array arr = Napi::Array::New(env, res_.facets.size());
    for (size_t i = 0; i < res_.facets.size(); ++i) {
      const auto& f = res_.facets[i];
      Napi::Object fo = Napi::Object::New(env);
      fo.Set("id", Napi::Number::New(env, f.id));
      fo.Set("pointCount", Napi::Number::New(env, static_cast<double>(f.point_count)));
      fo.Set("dipDeg", Napi::Number::New(env, f.dip_deg));
      fo.Set("dipDirDeg", Napi::Number::New(env, f.dip_dir_deg));
      fo.Set("area", Napi::Number::New(env, f.area));
      fo.Set("rms", Napi::Number::New(env, f.rms));
      Napi::Array cen = Napi::Array::New(env, 3);
      Napi::Array nrm = Napi::Array::New(env, 3);
      Napi::Array col = Napi::Array::New(env, 3);
      for (uint32_t k = 0; k < 3; ++k) {
        cen.Set(k, Napi::Number::New(env, f.centroid[k]));
        nrm.Set(k, Napi::Number::New(env, f.normal[k]));
        col.Set(k, Napi::Number::New(env, f.color[k]));
      }
      fo.Set("centroid", cen);
      fo.Set("normal", nrm);
      fo.Set("color", col);
      arr.Set(static_cast<uint32_t>(i), fo);
    }
    o.Set("facets", arr);
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  cnori::FacetsParams params_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::FacetsResult res_;
  cnori::CloudSummary labeled_sum_;
  cnori::MeshSummary mesh_sum_;
};

Napi::Value ExtractFacetsAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::FacetsParams p{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("maxDistance")) p.max_distance = o.Get("maxDistance").ToNumber().FloatValue();
    if (o.Has("maxAngleDeg")) p.max_angle_deg = o.Get("maxAngleDeg").ToNumber().FloatValue();
    if (o.Has("minPoints")) p.min_points = static_cast<size_t>(o.Get("minPoints").ToNumber().Int64Value());
    if (o.Has("maxEdgeLength")) p.max_edge_length = o.Get("maxEdgeLength").ToNumber().FloatValue();
    if (o.Has("generateMesh")) p.generate_mesh = o.Get("generateMesh").ToBoolean().Value();
    if (o.Get("unit").IsString()) p.unit = o.Get("unit").As<Napi::String>().Utf8Value();
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new FacetsWorker(env, std::move(cloud), p, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class VirtualBroomWorker : public Napi::AsyncWorker {
public:
  VirtualBroomWorker(Napi::Env env, cnori::CloudVersionPtr cloud, cnori::VirtualBroomParams params,
                     uint32_t job_id, std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), params_(std::move(params)),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::run_virtual_broom(*cloud_, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const uint32_t cid = cnori::CloudRegistry::global().add(std::move(res_.clean_cloud));
      clean_sum_ = cnori::CloudRegistry::global().summarize(cid);
      const uint32_t rid = cnori::CloudRegistry::global().add(std::move(res_.removed_cloud));
      rem_sum_ = cnori::CloudRegistry::global().summarize(rid);
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Virtual broom")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("cleanCloud", cloud_summary_to_js(env, clean_sum_));
    o.Set("removedCloud", cloud_summary_to_js(env, rem_sum_));
    o.Set("cleanCount", Napi::Number::New(env, static_cast<double>(res_.clean_count)));
    o.Set("removedCount", Napi::Number::New(env, static_cast<double>(res_.removed_count)));
    o.Set("windowsSwept", Napi::Number::New(env, static_cast<double>(res_.windows_swept)));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  cnori::VirtualBroomParams params_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::VirtualBroomResult res_;
  cnori::CloudSummary clean_sum_, rem_sum_;
};

Napi::Value RunVirtualBroomAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::VirtualBroomParams p{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("broomWidth")) p.broom_width = o.Get("broomWidth").ToNumber().FloatValue();
    if (o.Has("stepLength")) p.step_length = o.Get("stepLength").ToNumber().FloatValue();
    if (o.Has("aboveThickness")) p.above_thickness = o.Get("aboveThickness").ToNumber().FloatValue();
    if (o.Has("belowThickness")) p.below_thickness = o.Get("belowThickness").ToNumber().FloatValue();
    if (o.Has("autoAxisX")) p.auto_axis_x = o.Get("autoAxisX").ToBoolean().Value();
    if (o.Has("pathPoints") && o.Get("pathPoints").IsArray()) {
      Napi::Array arr = o.Get("pathPoints").As<Napi::Array>();
      for (uint32_t i = 0; i < arr.Length(); ++i) {
        if (!arr.Get(i).IsArray()) continue;
        Napi::Array pt = arr.Get(i).As<Napi::Array>();
        if (pt.Length() >= 3) {
          p.path_points.push_back({
              pt.Get(0u).ToNumber().FloatValue(),
              pt.Get(1u).ToNumber().FloatValue(),
              pt.Get(2u).ToNumber().FloatValue()});
        }
      }
    }
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new VirtualBroomWorker(env, std::move(cloud), std::move(p), job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

class LabelSurfacesWorker : public Napi::AsyncWorker {
public:
  LabelSurfacesWorker(Napi::Env env, cnori::CloudVersionPtr cloud,
                      cnori::LabelConnectedSurfacesParams params, uint32_t job_id,
                      std::shared_ptr<cnori::CancellationToken> token, Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env), cloud_(std::move(cloud)), params_(params),
        job_id_(job_id), token_(std::move(token)), deferred_(deferred) {}
  void Execute() override {
    auto reporter = job_reporter(job_id_);
    res_ = cnori::label_connected_surfaces(*cloud_, params_, token_.get(), &reporter);
    if (!stop_before_commit(res_, token_)) {
      const uint32_t lid = cnori::CloudRegistry::global().add(std::move(res_.labeled_cloud));
      labeled_sum_ = cnori::CloudRegistry::global().summarize(lid);
      for (auto& sc : res_.split_clouds) {
        const uint32_t sid = cnori::CloudRegistry::global().add(std::move(sc));
        split_sums_.push_back(cnori::CloudRegistry::global().summarize(sid));
      }
    }
  }
  void OnOK() override {
    end_job(job_id_);
    Napi::Env env = Env();
    if (!res_.ok) {
      deferred_.Reject(Napi::Error::New(env, failure_message(res_, "Label connected surfaces")).Value());
      return;
    }
    Napi::Object o = Napi::Object::New(env);
    o.Set("ok", Napi::Boolean::New(env, true));
    o.Set("labeledCloud", cloud_summary_to_js(env, labeled_sum_));
    o.Set("assignedPoints", Napi::Number::New(env, static_cast<double>(res_.assigned_points)));
    o.Set("elapsedMs", Napi::Number::New(env, res_.elapsed_ms));
    Napi::Array surfs = Napi::Array::New(env, res_.surfaces.size());
    for (size_t i = 0; i < res_.surfaces.size(); ++i) {
      const auto& s = res_.surfaces[i];
      Napi::Object so = Napi::Object::New(env);
      so.Set("id", Napi::Number::New(env, s.id));
      so.Set("pointCount", Napi::Number::New(env, static_cast<double>(s.point_count)));
      Napi::Array cen = Napi::Array::New(env, 3);
      Napi::Array nrm = Napi::Array::New(env, 3);
      Napi::Array col = Napi::Array::New(env, 3);
      for (uint32_t k = 0; k < 3; ++k) {
        cen.Set(k, Napi::Number::New(env, s.centroid[k]));
        nrm.Set(k, Napi::Number::New(env, s.mean_normal[k]));
        col.Set(k, Napi::Number::New(env, s.color[k]));
      }
      so.Set("centroid", cen);
      so.Set("meanNormal", nrm);
      so.Set("color", col);
      surfs.Set(static_cast<uint32_t>(i), so);
    }
    o.Set("surfaces", surfs);
    Napi::Array splits = Napi::Array::New(env, split_sums_.size());
    for (size_t i = 0; i < split_sums_.size(); ++i) splits.Set(static_cast<uint32_t>(i), cloud_summary_to_js(env, split_sums_[i]));
    o.Set("splitClouds", splits);
    deferred_.Resolve(o);
  }
  void OnError(const Napi::Error& e) override {
    end_job(job_id_);
    deferred_.Reject(e.Value());
  }
private:
  cnori::CloudVersionPtr cloud_;
  cnori::LabelConnectedSurfacesParams params_;
  uint32_t job_id_;
  std::shared_ptr<cnori::CancellationToken> token_;
  Napi::Promise::Deferred deferred_;
  cnori::LabelConnectedSurfacesResult res_;
  cnori::CloudSummary labeled_sum_;
  std::vector<cnori::CloudSummary> split_sums_;
};

Napi::Value LabelConnectedSurfacesAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (cloudId, params?)").ThrowAsJavaScriptException();
    return env.Null();
  }
  auto cloud = cnori::CloudRegistry::global().get(info[0].As<Napi::Number>().Uint32Value());
  auto deferred = Napi::Promise::Deferred::New(env);
  if (!cloud) {
    deferred.Reject(Napi::Error::New(env, "Cloud ID not found").Value());
    return deferred.Promise();
  }
  cnori::LabelConnectedSurfacesParams p{};
  if (info.Length() >= 2 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    if (o.Has("maxGap")) p.max_gap = o.Get("maxGap").ToNumber().FloatValue();
    if (o.Has("maxNormalAngleDeg")) p.max_normal_angle_deg = o.Get("maxNormalAngleDeg").ToNumber().FloatValue();
    if (o.Has("maxColorDiff")) p.max_color_diff = o.Get("maxColorDiff").ToNumber().FloatValue();
    if (o.Has("minPoints")) p.min_points = static_cast<size_t>(o.Get("minPoints").ToNumber().Int64Value());
    if (o.Has("autoColor")) p.auto_color = o.Get("autoColor").ToBoolean().Value();
    if (o.Has("splitClouds")) p.split_clouds = o.Get("splitClouds").ToBoolean().Value();
    if (o.Has("maxSplitClouds")) p.max_split_clouds = static_cast<size_t>(o.Get("maxSplitClouds").ToNumber().Int64Value());
  }
  std::shared_ptr<cnori::CancellationToken> token;
  const uint32_t job_id = acquire_job(token);
  auto* worker = new LabelSurfacesWorker(env, std::move(cloud), p, job_id, std::move(token), deferred);
  worker->Queue();
  return deferred.Promise();
}

/// 12.1a: setIdBase(base) — called once by the engine host, before anything is loaded.
Napi::Value SetIdBase(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expected (base)").ThrowAsJavaScriptException();
    return env.Undefined();
  }
  cnori::CloudRegistry::global().set_id_base(info[0].As<Napi::Number>().Uint32Value());
  return env.Undefined();
}

Napi::Object Init(Napi::Env env, Napi::Object exports) {
  // Phase 0
  exports.Set("getSystemInfo", Napi::Function::New(env, GetSystemInfo));
  exports.Set("setIdBase", Napi::Function::New(env, SetIdBase));
  exports.Set("computeMinMax", Napi::Function::New(env, ComputeMinMax));
  exports.Set("createZeroCopyTestSpiral", Napi::Function::New(env, CreateZeroCopyTestSpiral));
  exports.Set("testSpiralAsync", Napi::Function::New(env, TestSpiralAsync));
  exports.Set("simdMinMaxProbeAsync", Napi::Function::New(env, SimdMinMaxProbeAsync));
  // Phase 1
  exports.Set("loadCloudAsync", Napi::Function::New(env, LoadCloudAsync));
  exports.Set("generateSyntheticCloudAsync", Napi::Function::New(env, GenerateSyntheticCloudAsync));
  exports.Set("saveCloudAsync", Napi::Function::New(env, SaveCloudAsync));
  exports.Set("cancelJob", Napi::Function::New(env, CancelJob));
  exports.Set("beginJob", Napi::Function::New(env, BeginJob));
  exports.Set("endPendingJob", Napi::Function::New(env, EndPendingJob));
  exports.Set("getJobStats", Napi::Function::New(env, GetJobStats));
  exports.Set("setCacheBudget", Napi::Function::New(env, SetCacheBudget));
  exports.Set("getCacheStats", Napi::Function::New(env, GetCacheStats));
  exports.Set("listClouds", Napi::Function::New(env, ListClouds));
  exports.Set("removeCloud", Napi::Function::New(env, RemoveCloud));
  exports.Set("restoreCloudVersion", Napi::Function::New(env, RestoreCloudVersion));
  exports.Set("releaseCloudVersions", Napi::Function::New(env, ReleaseCloudVersions));
  exports.Set("getCloudPreviewBuffer", Napi::Function::New(env, GetCloudPreviewBuffer));
  exports.Set("getCloudLabels", Napi::Function::New(env, GetCloudLabels));
  // Phase 2
  exports.Set("buildOctreeAsync", Napi::Function::New(env, BuildOctreeAsync));
  exports.Set("openCnoriCacheAsync", Napi::Function::New(env, OpenCnoriCacheAsync));
  exports.Set("finishCnoriOpenAsync", Napi::Function::New(env, FinishCnoriOpenAsync));
  exports.Set("saveCnoriCacheAsync", Napi::Function::New(env, SaveCnoriCacheAsync));
  exports.Set("removeOctree", Napi::Function::New(env, RemoveOctree));
  exports.Set("removeRaster", Napi::Function::New(env, RemoveRaster));
  exports.Set("getRegistryStats", Napi::Function::New(env, GetRegistryStats));
  exports.Set("fetchOctreeTilesBatch", Napi::Function::New(env, FetchOctreeTilesBatch));
  // Phase 3
  exports.Set("computeScalarHistogram", Napi::Function::New(env, ComputeScalarHistogram));
  exports.Set("filterCloudByScalarAsync", Napi::Function::New(env, FilterCloudByScalarAsync));
  exports.Set("cloneCloud", Napi::Function::New(env, CloneCloud));
  exports.Set("mergeClouds", Napi::Function::New(env, MergeClouds));
  exports.Set("applyTransformToCloud", Napi::Function::New(env, ApplyTransformToCloud));
  // Phase 4
  exports.Set("pickPointOctree", Napi::Function::New(env, PickPointOctree));
  exports.Set("sampleElevationProfile", Napi::Function::New(env, SampleElevationProfile));
  exports.Set("clipCloudByBoxAsync", Napi::Function::New(env, ClipCloudByBoxAsync));
  exports.Set("repeatSliceCloudAsync", Napi::Function::New(env, RepeatSliceCloudAsync));
  exports.Set("segmentCloudPolygonAsync", Napi::Function::New(env, SegmentCloudPolygonAsync));
  exports.Set("segmentCloudBrushAsync", Napi::Function::New(env, SegmentCloudBrushAsync));
  // Phase 5
  exports.Set("subsampleCloudAsync", Napi::Function::New(env, SubsampleCloudAsync));
  exports.Set("filterOutliersAsync", Napi::Function::New(env, FilterOutliersAsync));
  exports.Set("estimateNormalsAsync", Napi::Function::New(env, EstimateNormalsAsync));
  exports.Set("computeGeometricFeaturesAsync", Napi::Function::New(env, ComputeGeometricFeaturesAsync));
  exports.Set("extractConnectedComponentsAsync", Napi::Function::New(env, ExtractConnectedComponentsAsync));
  exports.Set("regionGrowSmoothSurfacesAsync", Napi::Function::New(env, RegionGrowSmoothSurfacesAsync));
  exports.Set("evaluateSfExpressionAsync", Napi::Function::New(env, EvaluateSfExpressionAsync));
  exports.Set("computeCloudDnaAsync", Napi::Function::New(env, ComputeCloudDnaAsync));
  // Phase 6
  exports.Set("loadMeshAsync", Napi::Function::New(env, LoadMeshAsync));
  exports.Set("probePlyAsync", Napi::Function::New(env, ProbePlyAsync));
  exports.Set("probePointFileAsync", Napi::Function::New(env, ProbePointFileAsync));
  exports.Set("ingestCloudToCnoriAsync", Napi::Function::New(env, IngestCloudToCnoriAsync));
  exports.Set("saveMeshAsync", Napi::Function::New(env, SaveMeshAsync));
  exports.Set("createDemoMesh", Napi::Function::New(env, CreateDemoMesh));
  exports.Set("removeMesh", Napi::Function::New(env, RemoveMesh));
  exports.Set("applyTransformToMesh", Napi::Function::New(env, ApplyTransformToMesh));
  exports.Set("moveMesh", Napi::Function::New(env, MoveMesh));
  exports.Set("getMeshBuffers", Napi::Function::New(env, GetMeshBuffers));
  exports.Set("samplePointsOnMeshAsync", Napi::Function::New(env, SamplePointsOnMeshAsync));
  exports.Set("alignPointPairs", Napi::Function::New(env, AlignPointPairs));
  exports.Set("alignByTargetLabelsAsync", Napi::Function::New(env, AlignByTargetLabelsAsync));
  exports.Set("runIcpAsync", Napi::Function::New(env, RunIcpAsync));
  exports.Set("computeC2CDistanceAsync", Napi::Function::New(env, ComputeC2CDistanceAsync));
  exports.Set("computeC2MDistanceAsync", Napi::Function::New(env, ComputeC2MDistanceAsync));
  exports.Set("computeM3C2DistanceAsync", Napi::Function::New(env, ComputeM3C2DistanceAsync));
  // Phase 7
  exports.Set("saveE57MultiAsync", Napi::Function::New(env, SaveE57MultiAsync));
  exports.Set("loadVectorPolylinesAsync", Napi::Function::New(env, LoadVectorPolylinesAsync));
  exports.Set("saveLineGeometryAsync", Napi::Function::New(env, SaveLineGeometryAsync));
  exports.Set("loadLineGeometryAsync", Napi::Function::New(env, LoadLineGeometryAsync));
  exports.Set("runCsfAsync", Napi::Function::New(env, RunCsfAsync));
  exports.Set("rasterizeCloudAsync", Napi::Function::New(env, RasterizeCloudAsync));
  exports.Set("exportGeoTiffAsync", Napi::Function::New(env, ExportGeoTiffAsync));
  exports.Set("exportContoursAsync", Napi::Function::New(env, ExportContoursAsync));
  exports.Set("computeVolume2d5Async", Napi::Function::New(env, ComputeVolume2d5Async));
  exports.Set("reconstructDelaunayAsync", Napi::Function::New(env, ReconstructDelaunayAsync));
  exports.Set("reconstructPoissonAsync", Napi::Function::New(env, ReconstructPoissonAsync));
  exports.Set("detectRansacPrimitivesAsync", Napi::Function::New(env, DetectRansacPrimitivesAsync));
  exports.Set("extractFacetsAsync", Napi::Function::New(env, ExtractFacetsAsync));
  exports.Set("runVirtualBroomAsync", Napi::Function::New(env, RunVirtualBroomAsync));
  exports.Set("labelConnectedSurfacesAsync", Napi::Function::New(env, LabelConnectedSurfacesAsync));
  return exports;
}

} // namespace

NODE_API_MODULE(cnori_native, Init)
