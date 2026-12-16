#pragma once

// H-15: robust orient2d / incircle (Shewchuk, "Adaptive Precision Floating-Point Arithmetic and
// Fast Robust Geometric Predicates"). A plain floating-point evaluation is accepted when its
// magnitude exceeds Shewchuk's forward error bound; otherwise the sign is computed exactly with
// floating-point expansion arithmetic (Two-Sum, Two-Product via Dekker splitting, linear merge
// sums), so near-degenerate input (regular grids, cocircular points, large coordinates) always
// gets the exact sign. The exact stage uses fixed stack buffers: no heap allocation.
//
// Requires IEEE-754 binary64 with round-to-nearest-even and no extended precision (x64 SSE2,
// ARM64). Not for ISA-specific translation units (AGENTS §2a.7): plain inline functions only.

#include <cmath>

namespace cnori::robust {

namespace detail {

inline void two_sum(double a, double b, double& x, double& y) noexcept {
  x = a + b;
  const double bv = x - a;
  const double av = x - bv;
  y = (a - av) + (b - bv);
}

// |a| >= |b| (or a == 0)
inline void fast_two_sum(double a, double b, double& x, double& y) noexcept {
  x = a + b;
  y = b - (x - a);
}

inline void split(double a, double& hi, double& lo) noexcept {
  constexpr double kSplitter = 134217729.0;  // 2^27 + 1
  const double c = kSplitter * a;
  const double abig = c - a;
  hi = c - abig;
  lo = a - hi;
}

// x + y == a * b exactly (Dekker; valid while |a * b| is far from overflow / underflow). Exact
// only if the compiler does not fuse `x - ahi * bhi` and the like into an FMA.
inline void two_product_dekker(double a, double b, double& x, double& y) noexcept {
  x = a * b;
  double ahi = 0.0, alo = 0.0, bhi = 0.0, blo = 0.0;
  split(a, ahi, alo);
  split(b, bhi, blo);
  const double err1 = x - ahi * bhi;
  const double err2 = err1 - alo * bhi;
  const double err3 = err2 - ahi * blo;
  y = alo * blo - err3;
}

// x + y == a * b exactly: a correctly rounded fma yields the product's rounding error directly,
// and there is nothing left for the compiler to contract differently.
inline void two_product_fma(double a, double b, double& x, double& y) noexcept {
  x = a * b;
  y = std::fma(a, b, -x);
}

// H-15 review: GCC / Clang may contract `a * b - c` into an FMA (Clang by default within a
// statement, GCC with -ffp-contract=fast; FMA is baseline on ARM64), which breaks Dekker's error
// terms. MSVC does not contract by default (VS 2022+, no /fp:contract), and on its x64 SSE2
// baseline std::fma is a library call, so MSVC keeps Dekker and every other compiler uses fma.
inline void two_product(double a, double b, double& x, double& y) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  two_product_dekker(a, b, x, y);
#else
  two_product_fma(a, b, x, y);
#endif
}

// Expansions: arrays of non-overlapping components in increasing magnitude, zeros eliminated, at
// least one component (zero is {0.0}).

/// h = e + f (Shewchuk fast_expansion_sum_zeroelim, bounds-checked). h holds elen + flen.
inline int sum(int elen, const double* e, int flen, const double* f, double* h) noexcept {
  int ei = 0, fi = 0, hi = 0;
  auto next = [&]() noexcept -> double {  // the smaller-magnitude head of e and f
    if (fi >= flen || (ei < elen && (f[fi] > e[ei]) == (f[fi] > -e[ei]))) return e[ei++];
    return f[fi++];
  };
  double q = next();
  while (ei < elen || fi < flen) {
    double qn = 0.0, hh = 0.0;
    two_sum(q, next(), qn, hh);
    q = qn;
    if (hh != 0.0) h[hi++] = hh;
  }
  if (q != 0.0 || hi == 0) h[hi++] = q;
  return hi;
}

/// h = e * b (Shewchuk scale_expansion_zeroelim). h holds 2 * elen.
inline int scale(int elen, const double* e, double b, double* h) noexcept {
  int hi = 0;
  double q = 0.0, hh = 0.0;
  two_product(e[0], b, q, hh);
  if (hh != 0.0) h[hi++] = hh;
  for (int i = 1; i < elen; ++i) {
    double p1 = 0.0, p0 = 0.0, s = 0.0;
    two_product(e[i], b, p1, p0);
    two_sum(q, p0, s, hh);
    if (hh != 0.0) h[hi++] = hh;
    fast_two_sum(p1, s, q, hh);
    if (hh != 0.0) h[hi++] = hh;
  }
  if (q != 0.0 || hi == 0) h[hi++] = q;
  return hi;
}

/// h = e * f. h holds 2 * elen * flen; scratch holds 2 * elen * flen + 2 * elen.
inline int mul(int elen, const double* e, int flen, const double* f, double* h, double* scratch) noexcept {
  double* s = scratch;              // e * f[i], 2 * elen
  double* acc = scratch + 2 * elen;  // running sum, alternates with h
  int hlen = scale(elen, e, f[0], h);
  for (int i = 1; i < flen; ++i) {
    const int slen = scale(elen, e, f[i], s);
    const int alen = sum(hlen, h, slen, s, acc);
    for (int k = 0; k < alen; ++k) h[k] = acc[k];
    hlen = alen;
  }
  return hlen;
}

/// h = a - b exactly (1 or 2 components).
inline int diff(double a, double b, double* h) noexcept {
  double x = 0.0, y = 0.0;
  two_sum(a, -b, x, y);
  int n = 0;
  if (y != 0.0) h[n++] = y;
  if (x != 0.0 || n == 0) h[n++] = x;
  return n;
}

inline void negate(int n, double* e) noexcept {
  for (int i = 0; i < n; ++i) e[i] = -e[i];
}

inline double sign_of(int n, const double* e) noexcept {
  const double top = e[n - 1];  // largest component; zero only if the value is zero
  return top > 0.0 ? 1.0 : (top < 0.0 ? -1.0 : 0.0);
}

/// h = x*y - z*w for 2-component inputs. h holds 16.
inline int cross(int xl, const double* x, int yl, const double* y, int zl, const double* z, int wl, const double* w,
                 double* h) noexcept {
  double a[8], b[8], scratch[16];
  const int al = mul(xl, x, yl, y, a, scratch);
  const int bl = mul(zl, z, wl, w, b, scratch);
  negate(bl, b);
  return sum(al, a, bl, b, h);
}

constexpr double kEps = 1.1102230246251565e-16;  // 2^-53
constexpr double kCcwErrBoundA = (3.0 + 16.0 * kEps) * kEps;
constexpr double kIccErrBoundA = (10.0 + 96.0 * kEps) * kEps;

inline double orient2d_exact(double ax, double ay, double bx, double by, double cx, double cy) noexcept {
  double acx[2], bcy[2], acy[2], bcx[2], det[16];
  const int l1 = diff(ax, cx, acx), l2 = diff(by, cy, bcy);
  const int l3 = diff(ay, cy, acy), l4 = diff(bx, cx, bcx);
  const int n = cross(l1, acx, l2, bcy, l3, acy, l4, bcx, det);
  return sign_of(n, det);
}

inline double incircle_exact(double ax, double ay, double bx, double by, double cx, double cy, double dx,
                             double dy) noexcept {
  double adx[2], ady[2], bdx[2], bdy[2], cdx[2], cdy[2];
  const int ladx = diff(ax, dx, adx), lady = diff(ay, dy, ady);
  const int lbdx = diff(bx, dx, bdx), lbdy = diff(by, dy, bdy);
  const int lcdx = diff(cx, dx, cdx), lcdy = diff(cy, dy, cdy);

  // term = lift(p) * cross, for the three rows; each <= 16 x 16 -> 512 components.
  auto term = [](int lx, const double* px, int ly, const double* py, int lc, const double* c, double* out) noexcept {
    double xx[8], yy[8], lift[16], scratch[16];
    const int lxx = mul(lx, px, lx, px, xx, scratch);
    const int lyy = mul(ly, py, ly, py, yy, scratch);
    const int ll = sum(lxx, xx, lyy, yy, lift);
    double big_scratch[2 * 16 * 16 + 2 * 16];
    return mul(ll, lift, lc, c, out, big_scratch);
  };
  double c[16], t1[512], t2[512], t3[512], s12[1024], all[1536];
  int lc = cross(lbdx, bdx, lcdy, cdy, lcdx, cdx, lbdy, bdy, c);
  const int l1 = term(ladx, adx, lady, ady, lc, c, t1);
  lc = cross(lcdx, cdx, lady, ady, ladx, adx, lcdy, cdy, c);
  const int l2 = term(lbdx, bdx, lbdy, bdy, lc, c, t2);
  lc = cross(ladx, adx, lbdy, bdy, lbdx, bdx, lady, ady, c);
  const int l3 = term(lcdx, cdx, lcdy, cdy, lc, c, t3);
  const int l12 = sum(l1, t1, l2, t2, s12);
  const int n = sum(l12, s12, l3, t3, all);
  return sign_of(n, all);
}

}  // namespace detail

/// > 0 if (a, b, c) turns counter-clockwise, < 0 clockwise, 0 if collinear (sign exact).
inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy) noexcept {
  const double detleft = (ax - cx) * (by - cy);
  const double detright = (ay - cy) * (bx - cx);
  const double det = detleft - detright;
  const double detsum = std::abs(detleft) + std::abs(detright);
  if (std::abs(det) >= detail::kCcwErrBoundA * detsum && (det != 0.0 || detsum == 0.0)) return det;
  return detail::orient2d_exact(ax, ay, bx, by, cx, cy);
}

/// > 0 if d lies inside the circle through the counter-clockwise (a, b, c), < 0 outside,
/// 0 if cocircular (sign exact).
inline double incircle(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) noexcept {
  const double adx = ax - dx, ady = ay - dy;
  const double bdx = bx - dx, bdy = by - dy;
  const double cdx = cx - dx, cdy = cy - dy;
  const double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
  const double alift = adx * adx + ady * ady;
  const double cdxady = cdx * ady, adxcdy = adx * cdy;
  const double blift = bdx * bdx + bdy * bdy;
  const double adxbdy = adx * bdy, bdxady = bdx * ady;
  const double clift = cdx * cdx + cdy * cdy;
  const double det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
  const double permanent = (std::abs(bdxcdy) + std::abs(cdxbdy)) * alift +
                           (std::abs(cdxady) + std::abs(adxcdy)) * blift +
                           (std::abs(adxbdy) + std::abs(bdxady)) * clift;
  if (std::abs(det) > detail::kIccErrBoundA * permanent) return det;
  return detail::incircle_exact(ax, ay, bx, by, cx, cy, dx, dy);
}

}  // namespace cnori::robust
