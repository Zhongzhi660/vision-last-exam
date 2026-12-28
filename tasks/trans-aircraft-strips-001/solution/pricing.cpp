// Exact separation for an assignment of six decks structured as a triangular
// prism. One row of output is the lowest reduced cost per fixed pair of
// planform drawings.
#include <algorithm>
#include <cstdint>
#include <vector>
using cost_t = int64_t;
struct Option {
  cost_t cost;
  int index;
  bool operator<(const Option &other) const { return cost < other.cost; }
};
extern "C" void price(int n, const cost_t *costs, const cost_t *node,
                      const int *known, cost_t penalty, cost_t target,
                      cost_t *result, int *choices) {
  const int m = n * n;
  const cost_t *pu = costs, *fv = pu + m, *sw = fv + m, *pf = sw + m,
               *ps = pf + m, *fs = ps + m, *uv = fs + m, *uw = uv + m,
               *vw = uw + m;
  std::vector<cost_t> b(m), c(m);
  for (int i = 0; i < m; i++) {
    b[i] = fv[i] - node[n + i / n] - node[4 * n + i % n];
    c[i] = sw[i] - node[2 * n + i / n] - node[5 * n + i % n];
  }
  const cost_t bm = *std::min_element(b.begin(), b.end());
  const cost_t cm = *std::min_element(c.begin(), c.end());
  std::vector<Option> fb(m), sc(m);
  for (int i = 0; i < m; i++) {
    int p = i / n, u = i % n;
    cost_t base = pu[i] - node[p] - node[3 * n + u];
    cost_t best = target - base;
    result[i] = target;
    if (bm + cm >= best)
      continue;
    int nb = 0, nc = 0;
    cost_t lowb = best - cm;
    for (int f = 0; f < n; f++) {
      const cost_t z = pf[p * n + f];
      if (z + bm + cm >= best)
        continue;
      for (int v = 0; v < n; v++) {
        const cost_t cost = z + uv[u * n + v] + b[f * n + v];
        if (cost + cm < best) {
          fb[nb++] = {cost, f * n + v};
          lowb = std::min(lowb, cost);
        }
      }
    }
    if (!nb)
      continue;
    for (int s = 0; s < n; s++) {
      const cost_t z = ps[p * n + s];
      if (z + cm + lowb >= best)
        continue;
      for (int w = 0; w < n; w++) {
        const cost_t cost = z + uw[u * n + w] + c[s * n + w];
        if (cost + lowb < best)
          sc[nc++] = {cost, s * n + w};
      }
    }
    if (!nc)
      continue;
    std::sort(fb.begin(), fb.begin() + nb);
    std::sort(sc.begin(), sc.begin() + nc);
    const int *row = known + 6 * p;
    for (int j = 0; j < nb && fb[j].cost + sc[0].cost < best; j++) {
      int f = fb[j].index / n, v = fb[j].index % n;
      for (int k = 0; k < nc && fb[j].cost + sc[k].cost < best; k++) {
        int s = sc[k].index / n, w = sc[k].index % n;
        cost_t total = fb[j].cost + sc[k].cost + fs[f * n + s] + vw[v * n + w];
        if (penalty && u == row[3] && f == row[1] && v == row[4] &&
            s == row[2] && w == row[5])
          total += penalty;
        if (total < best) {
          best = total;
          int *out = choices + 6 * i;
          out[0] = p;
          out[1] = f;
          out[2] = s;
          out[3] = u;
          out[4] = v;
          out[5] = w;
        }
      }
    }
    result[i] = base + best;
  }
}
