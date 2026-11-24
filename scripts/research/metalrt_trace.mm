// DYLD_INSERT_LIBRARIES interposer for the metalrt line: per-window statistics of the command buffers a process
// (MLX) commits - count, dispatches, GPU span per buffer, idle gaps between buffers, CPU time inside commit().
// Without Xcode (no xctrace / Metal System Trace) this is the available GPU timeline.
// C API (call through ctypes after the process started with the dylib inserted):
//   void metalrt_begin(void);                   reset accumulators
//   int  metalrt_end(char* buf, int n);         wait for completion handlers, write a JSON object, return length
// build: clang++ -O2 -fobjc-arc -dynamiclib -framework Metal -framework Foundation metalrt_trace.mm -o libmetalrt_trace.dylib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <mach/mach_time.h>
#include <atomic>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <cstdio>

static double now_ms() { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6; }
static std::atomic<uint64_t> g_dispatches{0}, g_encoders{0};
static std::atomic<uint64_t> g_committed{0}, g_completed{0};
static std::mutex g_mu;
struct Rec { double start, end; uint64_t dispatches; };   // seconds (GPUStartTime / GPUEndTime), dispatches in this buffer
static std::vector<Rec> g_recs;
static double g_commit_ms = 0;
static bool g_on = false;

static IMP orig_commit, orig_dt, orig_dth, orig_enc, orig_enc2;
static const void* kDispKey = &kDispKey;

static void bump(id self, uint64_t n) { g_dispatches += n; }

extern "C" void metalrt_begin(void) {
  std::lock_guard<std::mutex> l(g_mu);
  g_recs.clear(); g_commit_ms = 0; g_dispatches = 0; g_encoders = 0; g_committed = 0; g_completed = 0; g_on = true;
}

extern "C" int metalrt_end(char* buf, int n) {
  for (int i = 0; i < 20000 && g_completed.load() < g_committed.load(); i++) usleep(100);   // handlers run after completion
  std::lock_guard<std::mutex> l(g_mu);
  g_on = false;
  std::vector<Rec> r = g_recs; std::sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.start < b.start; });
  double span = 0, gaps = 0, gaps_big = 0, first = 0, last = 0, maxgap = 0; uint64_t disp = 0;
  for (size_t i = 0; i < r.size(); i++) {
    span += (r[i].end - r[i].start) * 1e3; disp += r[i].dispatches;
    if (i == 0) first = r[i].start; last = std::max(last, r[i].end);
    if (i) { double g = (r[i].start - r[i - 1].end) * 1e3; if (g > 0) { gaps += g; if (g > 0.05) gaps_big += g; maxgap = std::max(maxgap, g); } }
  }
  double busy = 0, cur_s = 0, cur_e = -1;   // union of [start,end] intervals: buffers may overlap in time
  for (auto& x : r) {
    if (cur_e < 0) { cur_s = x.start; cur_e = x.end; }
    else if (x.start <= cur_e) cur_e = std::max(cur_e, x.end);
    else { busy += cur_e - cur_s; cur_s = x.start; cur_e = x.end; }
  }
  if (cur_e >= 0) busy += cur_e - cur_s;
  busy *= 1e3;
  return snprintf(buf, n, "{\"busy_union_ms\":%.4f,\"cbs\":%zu,\"dispatches\":%llu,\"encoders\":%llu,\"gpu_span_ms\":%.4f,\"idle_between_cb_ms\":%.4f,\"idle_gaps_over_50us_ms\":%.4f,\"max_gap_ms\":%.4f,\"first_to_last_ms\":%.4f,\"commit_cpu_ms\":%.4f,\"committed\":%llu}",
                  busy, r.size(), (unsigned long long)g_dispatches.load(), (unsigned long long)g_encoders.load(), span, gaps, gaps_big, maxgap, (last - first) * 1e3, g_commit_ms,
                  (unsigned long long)g_committed.load());
}

// GPU idle intervals of the last window (after metalrt_end): [[start_s, end_s], ...] on the host clock
// (GPUStartTime/GPUEndTime are mach_absolute_time seconds, as Python's time.monotonic on macOS).
extern "C" int metalrt_gaps(char* buf, int n, double min_ms) {
  std::lock_guard<std::mutex> l(g_mu);
  std::vector<Rec> r = g_recs; std::sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.start < b.start; });
  int k = snprintf(buf, n, "[");
  double cur_e = -1;
  for (auto& x : r) {
    if (cur_e >= 0 && x.start - cur_e > min_ms * 1e-3 && k < n - 64) k += snprintf(buf + k, n - k, "%s[%.7f,%.7f]", k > 1 ? "," : "", cur_e, x.start);
    cur_e = std::max(cur_e, x.end);
  }
  k += snprintf(buf + k, n - k, "]");
  return k;
}
static void cap_cb_hook(id cb);   // per-buffer records of a capture window (defined with the capture state below)
static void swz_commit(id self, SEL _cmd) {
  cap_cb_hook(self);
  if (g_on) {
    g_committed++;
    uint64_t base = g_dispatches.load();
    // dispatches counted since the last commit belong to this buffer
    static std::atomic<uint64_t> last_mark{0};
    uint64_t prev = last_mark.exchange(base);
    uint64_t mine = base - prev;
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)self;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
      std::lock_guard<std::mutex> l(g_mu);
      if (g_on) g_recs.push_back({c.GPUStartTime, c.GPUEndTime, mine});
      g_completed++;
    }];
    double t0 = now_ms(); ((void (*)(id, SEL))orig_commit)(self, _cmd); double dt = now_ms() - t0;
    std::lock_guard<std::mutex> l(g_mu); g_commit_ms += dt;
  } else ((void (*)(id, SEL))orig_commit)(self, _cmd);
}


// ---------------------------------------------------------------------------------------------------------------
// Capture and replay of one step's dispatch stream (the CUDA-graph idea for MLX): the encoder calls MLX makes are
// recorded (pipeline, binding table, bytes, grid, barrier flags), then replayed on our own queue as (0) a serial
// encoder, (1) a concurrent encoder with the captured barriers, (2) an indirect command buffer with the captured
// barriers, (3) an ICB with a barrier before every command, and (4) one encoder per dispatch with timestamp samples
// (per-kernel durations by function name). Replay re-executes the step on the buffers the step left behind.
// buf is nil for a setBytes constant (cst) and also for a buffer bound while retain is off (key/len keep its identity and size).
struct Bind { int idx; id<MTLBuffer> buf; NSUInteger off; std::vector<uint8_t> bytes; void* key; NSUInteger len; bool cst; };
struct Cmd {
  id<MTLComputePipelineState> pso; std::vector<Bind> binds; std::vector<std::pair<int, NSUInteger>> tg;
  MTLSize grid, tpg; bool threads; bool barrier;
};
static std::vector<Cmd> g_cmds;
static bool g_cap = false;
static bool g_retain = true;       // false: a captured window keeps buffer identity and size only, never a reference (a streamed prefill binds every expert read buffer; retaining them held the whole checkpoint)
static bool g_pending_barrier = true;
static id<MTLComputePipelineState> g_cur_pso;
static id<MTLBuffer> g_buf[31]; static NSUInteger g_len[31]; static NSUInteger g_off[31]; static std::vector<uint8_t> g_bytes[31]; static bool g_has_bytes[31];
static NSUInteger g_tg[31];
static NSMapTable* g_psoName;       // pso pointer -> function name
static NSMapTable* g_psoDesc;       // pso pointer -> MTLComputePipelineDescriptor (copy) or MTLFunction
static std::mutex g_cap_mu;

static IMP o_setPSO, o_setBuf, o_setBytes, o_setTG, o_setOff, o_fence_wait, o_membar, o_membarRes, o_end, o_dispatch_tg, o_dispatch_th, o_newPSO1, o_newPSO2, o_newPSO3;
static void cap_dispatch(MTLSize grid, MTLSize tpg, bool threads) {
  if (!g_cap || !g_cur_pso) return;
  std::lock_guard<std::mutex> l(g_cap_mu);
  Cmd c; c.pso = g_cur_pso; c.grid = grid; c.tpg = tpg; c.threads = threads; c.barrier = g_pending_barrier; g_pending_barrier = false;
  for (int i = 0; i < 31; i++) {
    if (g_has_bytes[i]) c.binds.push_back({i, nil, 0, g_bytes[i], nullptr, 0, true});
    else if (g_buf[i]) c.binds.push_back({i, g_retain ? g_buf[i] : nil, g_off[i], {}, (__bridge void*)g_buf[i], g_len[i], false});
    if (g_tg[i]) c.tg.push_back({i, g_tg[i]});
  }
  g_cmds.push_back(std::move(c));
}
static void s_setPSO(id self, SEL c, id<MTLComputePipelineState> p) { if (g_cap) g_cur_pso = p; ((void (*)(id, SEL, id))o_setPSO)(self, c, p); }
static void s_setBuf(id self, SEL c, id<MTLBuffer> b, NSUInteger off, NSUInteger i) { if (g_cap && i < 31) { g_buf[i] = b; g_len[i] = b.length; g_off[i] = off; g_has_bytes[i] = false; } ((void (*)(id, SEL, id, NSUInteger, NSUInteger))o_setBuf)(self, c, b, off, i); }
static IMP o_setBufs;
static void s_setBufs(id self, SEL c, const id<MTLBuffer>* b, const NSUInteger* off, NSRange r) {
  if (g_cap) for (NSUInteger k = 0; k < r.length; k++) { NSUInteger i = r.location + k; if (i < 31) { g_buf[i] = b[k]; g_len[i] = b[k].length; g_off[i] = off[k]; g_has_bytes[i] = false; } }
  ((void (*)(id, SEL, const id<MTLBuffer>*, const NSUInteger*, NSRange))o_setBufs)(self, c, b, off, r);
}
static void s_setOff(id self, SEL c, NSUInteger off, NSUInteger i) { if (g_cap && i < 31) g_off[i] = off; ((void (*)(id, SEL, NSUInteger, NSUInteger))o_setOff)(self, c, off, i); }
static void s_setBytes(id self, SEL c, const void* b, NSUInteger len, NSUInteger i) {
  if (g_cap && i < 31) { g_bytes[i].assign((const uint8_t*)b, (const uint8_t*)b + len); g_has_bytes[i] = true; g_buf[i] = nil; }
  ((void (*)(id, SEL, const void*, NSUInteger, NSUInteger))o_setBytes)(self, c, b, len, i);
}
static void s_setTG(id self, SEL c, NSUInteger len, NSUInteger i) { if (g_cap && i < 31) g_tg[i] = len; ((void (*)(id, SEL, NSUInteger, NSUInteger))o_setTG)(self, c, len, i); }
static void s_fence_wait(id self, SEL c, id f) { if (g_cap) g_pending_barrier = true; ((void (*)(id, SEL, id))o_fence_wait)(self, c, f); }
static void s_membar(id self, SEL c, NSUInteger scope) { if (g_cap) g_pending_barrier = true; ((void (*)(id, SEL, NSUInteger))o_membar)(self, c, scope); }
static void s_membarRes(id self, SEL c, const id* r, NSUInteger n) { if (g_cap) g_pending_barrier = true; ((void (*)(id, SEL, const id*, NSUInteger))o_membarRes)(self, c, r, n); }
static void s_end(id self, SEL c) {
  if (g_cap) { g_pending_barrier = true; g_cur_pso = nil; for (int i = 0; i < 31; i++) { g_buf[i] = nil; g_has_bytes[i] = false; g_tg[i] = 0; } }
  ((void (*)(id, SEL))o_end)(self, c);
}
static void s_dtg(id self, SEL c, MTLSize a, MTLSize b) { if (g_on) g_dispatches++; cap_dispatch(a, b, false); ((void (*)(id, SEL, MTLSize, MTLSize))o_dispatch_tg)(self, c, a, b); }
static void s_dth(id self, SEL c, MTLSize a, MTLSize b) { if (g_on) g_dispatches++; cap_dispatch(a, b, true); ((void (*)(id, SEL, MTLSize, MTLSize))o_dispatch_th)(self, c, a, b); }
static void note_pso(id pso, id fn, id desc) {
  if (!pso) return;
  @synchronized (g_psoName) {
    NSString* nm = fn ? [(id<MTLFunction>)fn name] : (desc ? [[(MTLComputePipelineDescriptor*)desc computeFunction] name] : @"?");
    [g_psoName setObject:nm ?: @"?" forKey:(__bridge id)(__bridge void*)pso];
    [g_psoDesc setObject:(desc ? [desc copy] : fn) forKey:(__bridge id)(__bridge void*)pso];
  }
}
static id s_newPSO1(id self, SEL c, id fn, NSError** e) { id r = ((id (*)(id, SEL, id, NSError**))o_newPSO1)(self, c, fn, e); note_pso(r, fn, nil); return r; }
static id s_newPSO2(id self, SEL c, id fn, NSUInteger opt, id* refl, NSError** e) { id r = ((id (*)(id, SEL, id, NSUInteger, id*, NSError**))o_newPSO2)(self, c, fn, opt, refl, e); note_pso(r, fn, nil); return r; }
static id s_newPSO3(id self, SEL c, id desc, NSUInteger opt, id* refl, NSError** e) { id r = ((id (*)(id, SEL, id, NSUInteger, id*, NSError**))o_newPSO3)(self, c, desc, opt, refl, e); note_pso(r, nil, desc); return r; }

struct CbRec { size_t first, last; double start, end; bool done; };
static std::vector<CbRec> g_cbs;
static std::atomic<uint64_t> g_cb_committed{0}, g_cb_done{0};
extern "C" void metalrt_cap_begin(void) {
  std::lock_guard<std::mutex> l(g_cap_mu);
  g_cmds.clear(); g_cbs.clear(); g_cb_committed = 0; g_cb_done = 0; g_pending_barrier = true; g_cur_pso = nil; for (int i = 0; i < 31; i++) { g_buf[i] = nil; g_has_bytes[i] = false; g_tg[i] = 0; }
  g_cap = true;
}
extern "C" int metalrt_cap_end(void) { g_cap = false; std::lock_guard<std::mutex> l(g_cap_mu); return (int)g_cmds.size(); }
// retain=0: later captures keep buffer identity and size only (enough for metalrt_cap_dump*, not for replay); default 1.
extern "C" void metalrt_cap_retain(int on) { g_retain = on != 0; }
extern "C" void metalrt_cap_free(void) { std::lock_guard<std::mutex> l(g_cap_mu); g_cmds.clear(); g_cmds.shrink_to_fit(); }

// Ordered dump of the captured dispatches (refactor equivalence, yunshu_verify/refequiv): one line per dispatch,
// "name<TAB>gx,gy,gz<TAB>tx,ty,tz<TAB>T|G<TAB>barrier 0/1<TAB>binding count<TAB>threadgroup-memory bytes".
// Returns the full length; the output is truncated at n-1 bytes (call again with a bigger buffer if the return is >= n).
static NSString* pso_name(id<MTLComputePipelineState> p);
extern "C" long metalrt_cap_dump(char* out, long n) {
  @autoreleasepool {
    std::vector<Cmd> cmds; { std::lock_guard<std::mutex> l(g_cap_mu); cmds = g_cmds; }
    NSMutableString* s = [NSMutableString new];
    for (auto& c : cmds) {
      NSUInteger tgb = 0; for (auto& t : c.tg) tgb += t.second;
      [s appendFormat:@"%@\t%lu,%lu,%lu\t%lu,%lu,%lu\t%c\t%d\t%zu\t%lu\n", pso_name(c.pso),
        (unsigned long)c.grid.width, (unsigned long)c.grid.height, (unsigned long)c.grid.depth,
        (unsigned long)c.tpg.width, (unsigned long)c.tpg.height, (unsigned long)c.tpg.depth,
        c.threads ? 'T' : 'G', c.barrier ? 1 : 0, c.binds.size(), (unsigned long)tgb];
    }
    const char* u = s.UTF8String; long len = (long)strlen(u);
    if (out && n > 0) { long k = len < n - 1 ? len : n - 1; memcpy(out, u, k); out[k] = 0; }
    return len;
  }
}

// Per command buffer records of a capture window (per-op GPU time, yunshu_verify/refequiv/perop.py). With MLX_MAX_OPS_PER_BUFFER=1 every buffer
// holds one op, so its GPUStartTime..GPUEndTime is that op's GPU time and its dispatch index range [first,last) names the op's kernels.
static void cap_cb_hook(id cb) {
  if (!g_cap) return;
  size_t idx;
  { std::lock_guard<std::mutex> l(g_cap_mu); idx = g_cbs.size(); size_t first = idx ? g_cbs.back().last : 0; g_cbs.push_back({first, g_cmds.size(), 0, 0, false}); }
  g_cb_committed++;
  [(id<MTLCommandBuffer>)cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
    std::lock_guard<std::mutex> l(g_cap_mu);
    if (idx < g_cbs.size()) { g_cbs[idx].start = c.GPUStartTime; g_cbs[idx].end = c.GPUEndTime; g_cbs[idx].done = true; }
    g_cb_done++;
  }];
}
// One line per command buffer of the window: "first dispatch<TAB>last dispatch (exclusive)<TAB>start_us<TAB>end_us" (times relative to the first
// buffer's start; a buffer that has not completed is "-1<TAB>-1"). Waits up to 2 s for the handlers. Same return / truncation contract as the other dumps.
extern "C" long metalrt_cap_dump_cbs(char* out, long n) {
  for (int i = 0; i < 20000 && g_cb_done.load() < g_cb_committed.load(); i++) usleep(100);
  @autoreleasepool {
    std::vector<CbRec> r; { std::lock_guard<std::mutex> l(g_cap_mu); r = g_cbs; }
    double t0 = 0; for (auto& x : r) if (x.done) { t0 = x.start; break; }
    NSMutableString* s = [NSMutableString new];
    for (auto& x : r) {
      if (x.done) [s appendFormat:@"%zu\t%zu\t%.3f\t%.3f\n", x.first, x.last, (x.start - t0) * 1e6, (x.end - t0) * 1e6];
      else [s appendFormat:@"%zu\t%zu\t-1\t-1\n", x.first, x.last];
    }
    const char* u = s.UTF8String; long len = (long)strlen(u);
    if (out && n > 0) { long k = len < n - 1 ? len : n - 1; memcpy(out, u, k); out[k] = 0; }
    return len;
  }
}

// Bytes bound by each captured dispatch (cost model, yunshu_verify/refequiv/cost.py): one line per dispatch in the order of metalrt_cap_dump,
// "bound buffer bytes<TAB>setBytes bytes<TAB>distinct buffers<TAB>b1:size1,b2:size2,...", where size is MTLBuffer.length minus the bound offset
// (an upper bound of what the kernel reads or writes: the whole bound range, e.g. the full allocated KV buffer) and bN is the buffer's
// allocation id (the same buffer bound by two dispatches has the same id). Same return and truncation contract as metalrt_cap_dump.
extern "C" long metalrt_cap_dump_bytes(char* out, long n) {
  @autoreleasepool {
    std::vector<Cmd> cmds; { std::lock_guard<std::mutex> l(g_cap_mu); cmds = g_cmds; }
    NSMutableString* s = [NSMutableString new];
    std::unordered_map<void*, int> ids;
    for (auto& c : cmds) {
      unsigned long long bound = 0, consts = 0; int distinct = 0; NSMutableString* lst = [NSMutableString new];
      std::unordered_map<void*, bool> seen;
      for (auto& b : c.binds) {
        if (b.cst) { consts += b.bytes.size(); continue; }
        void* key = b.key;
        if (seen.count(key)) continue;
        seen[key] = true; distinct++;
        unsigned long long sz = b.len > b.off ? b.len - b.off : 0; bound += sz;
        int id = ids.emplace(key, (int)ids.size()).first->second;
        [lst appendFormat:@"%s%d:%llu", lst.length ? "," : "", id, sz];
      }
      [s appendFormat:@"%llu\t%llu\t%d\t%@\n", bound, consts, distinct, lst];
    }
    const char* u = s.UTF8String; long len = (long)strlen(u);
    if (out && n > 0) { long k = len < n - 1 ? len : n - 1; memcpy(out, u, k); out[k] = 0; }
    return len;
  }
}

static NSString* pso_name(id<MTLComputePipelineState> p) { NSString* n = [g_psoName objectForKey:(__bridge id)(__bridge void*)p]; return n ?: @"?"; }

static id<MTLComputePipelineState> icb_pso(id<MTLDevice> dev, id<MTLComputePipelineState> p, NSMapTable* cache) {
  id hit = [cache objectForKey:(__bridge id)(__bridge void*)p]; if (hit) return hit;
  id d = [g_psoDesc objectForKey:(__bridge id)(__bridge void*)p]; NSError* e = nil; id<MTLComputePipelineState> r = nil;
  if ([d isKindOfClass:[MTLComputePipelineDescriptor class]]) { MTLComputePipelineDescriptor* pd = [d copy]; pd.supportIndirectCommandBuffers = YES; r = [dev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&e]; }
  else if (d) { MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new]; pd.computeFunction = (id<MTLFunction>)d; pd.supportIndirectCommandBuffers = YES; r = [dev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&e]; }
  if (!r) { fprintf(stderr, "metalrt: ICB pso failed for %s: %s\n", pso_name(p).UTF8String, e ? e.localizedDescription.UTF8String : "no descriptor"); return nil; }
  [cache setObject:r forKey:(__bridge id)(__bridge void*)p]; return r;
}

// mode 0 serial, 1 concurrent+captured barriers, 2 ICB+captured barriers, 3 ICB all barriers. Returns JSON.
extern "C" int metalrt_replay(int mode, int reps, int steps_per_cb, char* out, int n) {
  @autoreleasepool {
    std::vector<Cmd> cmds; { std::lock_guard<std::mutex> l(g_cap_mu); cmds = g_cmds; }
    if (cmds.empty()) return snprintf(out, n, "{\"error\":\"no capture\"}");
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
    bool disp_swz = true; (void)disp_swz;
    // unique resources + bytes arena (ICB cannot setBytes)
    std::vector<id<MTLBuffer>> res; { NSMutableSet* seen = [NSMutableSet set]; for (auto& c : cmds) for (auto& b : c.binds) if (!b.cst && ![seen containsObject:b.buf]) { [seen addObject:b.buf]; res.push_back(b.buf); } }
    size_t arena_len = 16; for (auto& c : cmds) for (auto& b : c.binds) if (b.cst) arena_len += (b.bytes.size() + 15) & ~size_t(15);
    id<MTLBuffer> arena = [dev newBufferWithLength:arena_len options:MTLResourceStorageModeShared]; size_t ao = 0;
    std::vector<std::vector<NSUInteger>> byte_off(cmds.size());
    for (size_t i = 0; i < cmds.size(); i++) for (auto& b : cmds[i].binds) if (b.cst) { memcpy((char*)arena.contents + ao, b.bytes.data(), b.bytes.size()); byte_off[i].push_back(ao); ao += (b.bytes.size() + 15) & ~size_t(15); }
    id<MTLIndirectCommandBuffer> icb = nil; NSMapTable* icache = [NSMapTable strongToStrongObjectsMapTable];
    if (mode >= 2) {
      MTLIndirectCommandBufferDescriptor* idesc = [MTLIndirectCommandBufferDescriptor new];
      idesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads; idesc.inheritBuffers = NO; idesc.inheritPipelineState = NO; idesc.maxKernelBufferBindCount = 31;
      icb = [dev newIndirectCommandBufferWithDescriptor:idesc maxCommandCount:cmds.size() options:0];
      if (!icb) return snprintf(out, n, "{\"error\":\"icb alloc\"}");
      for (size_t i = 0; i < cmds.size(); i++) {
        Cmd& c = cmds[i]; id<MTLIndirectComputeCommand> ic = [icb indirectComputeCommandAtIndex:i];
        id<MTLComputePipelineState> ip = icb_pso(dev, c.pso, icache); if (!ip) return snprintf(out, n, "{\"error\":\"icb pso\"}");
        [ic setComputePipelineState:ip]; size_t bi = 0;
        for (auto& b : c.binds) { if (!b.cst) [ic setKernelBuffer:b.buf offset:b.off atIndex:b.idx]; else [ic setKernelBuffer:arena offset:byte_off[i][bi++] atIndex:b.idx]; }
        for (auto& t : c.tg) [ic setThreadgroupMemoryLength:t.second atIndex:t.first];
        if (c.threads) [ic concurrentDispatchThreads:c.grid threadsPerThreadgroup:c.tpg]; else [ic concurrentDispatchThreadgroups:c.grid threadsPerThreadgroup:c.tpg];
        if (mode == 3 || c.barrier) [ic setBarrier];
      }
    }
    std::vector<double> gpu, wall;
    for (int rep = 0; rep < reps + 1; rep++) {
      double t0 = now_ms(); std::vector<id<MTLCommandBuffer>> cbs;
      size_t per = (mode >= 2) ? cmds.size() : cmds.size();
      (void)steps_per_cb;
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> en = (mode == 1) ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
      if (mode >= 2) {
        for (auto b : res) [en useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [en useResource:arena usage:MTLResourceUsageRead];
        [en executeCommandsInBuffer:icb withRange:NSMakeRange(0, cmds.size())];
      } else {
        for (size_t i = 0; i < per; i++) {
          Cmd& c = cmds[i];
          if (mode == 1 && c.barrier && i) [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [en setComputePipelineState:c.pso];
          for (auto& b : c.binds) { if (!b.cst) [en setBuffer:b.buf offset:b.off atIndex:b.idx]; else [en setBytes:b.bytes.data() length:b.bytes.size() atIndex:b.idx]; }
          for (auto& t : c.tg) [en setThreadgroupMemoryLength:t.second atIndex:t.first];
          if (c.threads) [en dispatchThreads:c.grid threadsPerThreadgroup:c.tpg]; else [en dispatchThreadgroups:c.grid threadsPerThreadgroup:c.tpg];
        }
      }
      [en endEncoding]; double t1 = now_ms(); [cb commit]; [cb waitUntilCompleted]; double t2 = now_ms();
      if (cb.error) return snprintf(out, n, "{\"error\":\"%s\"}", cb.error.localizedDescription.UTF8String);
      if (rep == 0) continue;
      gpu.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3); wall.push_back(t2 - t0); (void)t1;
    }
    std::sort(gpu.begin(), gpu.end()); std::sort(wall.begin(), wall.end());
    return snprintf(out, n, "{\"mode\":%d,\"dispatches\":%zu,\"gpu_ms_median\":%.4f,\"gpu_ms_min\":%.4f,\"wall_ms_median\":%.4f,\"barriers\":%d}", mode, cmds.size(), gpu[gpu.size() / 2], gpu[0], wall[wall.size() / 2],
                    (int)std::count_if(cmds.begin(), cmds.end(), [](const Cmd& c) { return c.barrier; }));
  }
}

// Per-kernel durations: one encoder per dispatch with stage-boundary timestamp samples; aggregated by function name.
extern "C" int metalrt_profile(int topn, char* out, int n) {
  @autoreleasepool {
    std::vector<Cmd> cmds; { std::lock_guard<std::mutex> l(g_cap_mu); cmds = g_cmds; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCounterSet> ts = nil; for (id<MTLCounterSet> cs in dev.counterSets) if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
    if (!ts || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return snprintf(out, n, "{\"error\":\"no stage-boundary counters\"}");
    NSMutableDictionary<NSString*, NSMutableArray*>* agg = [NSMutableDictionary new];   // name -> [count, total_us, max_us]
    double total_us = 0; size_t done = 0; const size_t CH = 400;
    while (done < cmds.size()) {
      size_t m = std::min(CH, cmds.size() - done);
      MTLCounterSampleBufferDescriptor* sd = [MTLCounterSampleBufferDescriptor new]; sd.counterSet = ts; sd.storageMode = MTLStorageModeShared; sd.sampleCount = 2 * m;
      NSError* e = nil; id<MTLCounterSampleBuffer> sb = [dev newCounterSampleBufferWithDescriptor:sd error:&e]; if (!sb) return snprintf(out, n, "{\"error\":\"sample buffer\"}");
      MTLTimestamp c0, g0, c1, g1; [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      for (size_t i = 0; i < m; i++) {
        Cmd& c = cmds[done + i];
        MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
        pass.sampleBufferAttachments[0].sampleBuffer = sb; pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * i; pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * i + 1;
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDescriptor:pass];
        [en setComputePipelineState:c.pso];
        for (auto& b : c.binds) { if (!b.cst) [en setBuffer:b.buf offset:b.off atIndex:b.idx]; else [en setBytes:b.bytes.data() length:b.bytes.size() atIndex:b.idx]; }
        for (auto& t : c.tg) [en setThreadgroupMemoryLength:t.second atIndex:t.first];
        if (c.threads) [en dispatchThreads:c.grid threadsPerThreadgroup:c.tpg]; else [en dispatchThreadgroups:c.grid threadsPerThreadgroup:c.tpg];
        [en endEncoding];
      }
      [cb commit]; [cb waitUntilCompleted]; [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
      if (cb.error) return snprintf(out, n, "{\"error\":\"%s\"}", cb.error.localizedDescription.UTF8String);
      NSData* d = [sb resolveCounterRange:NSMakeRange(0, 2 * m)]; const MTLCounterResultTimestamp* r = (const MTLCounterResultTimestamp*)d.bytes;
      double scale = (g1 > g0) ? double(c1 - c0) / double(g1 - g0) : 1.0;   // ns per tick
      for (size_t i = 0; i < m; i++) {
        uint64_t a = r[2 * i].timestamp, b = r[2 * i + 1].timestamp; if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
        double us = double(b - a) * scale * 1e-3; total_us += us; NSString* nm = pso_name(cmds[done + i].pso);
        NSMutableArray* a3 = agg[nm]; if (!a3) { a3 = [NSMutableArray arrayWithObjects:@0, @0.0, @0.0, nil]; agg[nm] = a3; }
        a3[0] = @([a3[0] intValue] + 1); a3[1] = @([a3[1] doubleValue] + us); a3[2] = @(std::max([a3[2] doubleValue], us));
      }
      done += m;
    }
    NSArray* keys = [agg keysSortedByValueUsingComparator:^NSComparisonResult(NSMutableArray* x, NSMutableArray* y) { return [y[1] compare:x[1]]; }];
    NSMutableString* js = [NSMutableString stringWithFormat:@"{\"dispatches\":%zu,\"sum_kernel_us\":%.1f,\"top\":[", cmds.size(), total_us];
    int k = 0; for (NSString* nm in keys) { if (k++ >= topn) break; NSMutableArray* v = agg[nm];
      [js appendFormat:@"%@{\"name\":\"%@\",\"count\":%d,\"total_us\":%.1f,\"mean_us\":%.2f,\"max_us\":%.1f}", k > 1 ? @"," : @"", [nm stringByReplacingOccurrencesOfString:@"\"" withString:@""], [v[0] intValue], [v[1] doubleValue], [v[1] doubleValue] / [v[0] intValue], [v[2] doubleValue]]; }
    [js appendString:@"]}"];
    return snprintf(out, n, "%s", js.UTF8String);
  }
}

static IMP swizzle(Class c, SEL s, IMP n) {
  Method m = class_getInstanceMethod(c, s); if (!m) return nullptr;
  IMP o = method_getImplementation(m); method_setImplementation(m, n); return o;
}

__attribute__((constructor)) static void metalrt_init() {
  @autoreleasepool {
    g_psoName = [NSMapTable strongToStrongObjectsMapTable]; g_psoDesc = [NSMapTable strongToStrongObjectsMapTable];
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); if (!d) return;
    id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    Class ec = [en class];
    orig_commit = swizzle([cb class], @selector(commit), (IMP)swz_commit);
    o_dispatch_tg = swizzle(ec, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)s_dtg);
    o_dispatch_th = swizzle(ec, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)s_dth);
    o_setPSO = swizzle(ec, @selector(setComputePipelineState:), (IMP)s_setPSO);
    o_setBuf = swizzle(ec, @selector(setBuffer:offset:atIndex:), (IMP)s_setBuf);
    o_setBufs = swizzle(ec, @selector(setBuffers:offsets:withRange:), (IMP)s_setBufs);
    o_setOff = swizzle(ec, @selector(setBufferOffset:atIndex:), (IMP)s_setOff);
    o_setBytes = swizzle(ec, @selector(setBytes:length:atIndex:), (IMP)s_setBytes);
    o_setTG = swizzle(ec, @selector(setThreadgroupMemoryLength:atIndex:), (IMP)s_setTG);
    o_fence_wait = swizzle(ec, @selector(waitForFence:), (IMP)s_fence_wait);
    o_membar = swizzle(ec, @selector(memoryBarrierWithScope:), (IMP)s_membar);
    o_membarRes = swizzle(ec, @selector(memoryBarrierWithResources:count:), (IMP)s_membarRes);
    o_end = swizzle(ec, @selector(endEncoding), (IMP)s_end);
    Class dc = [d class];
    o_newPSO1 = swizzle(dc, @selector(newComputePipelineStateWithFunction:error:), (IMP)s_newPSO1);
    o_newPSO2 = swizzle(dc, @selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)s_newPSO2);
    o_newPSO3 = swizzle(dc, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)s_newPSO3);
    [en endEncoding];
    fprintf(stderr, "metalrt_trace: swizzled %s / %s / %s\n", class_getName([cb class]), class_getName(ec), class_getName(dc));
  }
}
