#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <optional>
#include <queue>
#include <tuple>

namespace py = pybind11;
using std::vector;
template <typename T> using Array = py::array_t<T, py::array::c_style>;

// Workers own their scratch space and write disjoint rows in input order.
template <class Worker> static void parallel(int jobs, Worker worker) {
    vector<std::future<void>> tasks;
    for (int lane = 1; lane < jobs; ++lane)
        tasks.push_back(std::async(std::launch::async, worker, lane));
    if (jobs) worker(0);
    for (auto& task : tasks) task.get();
}

// Snapshot the CSR once so validation holds while the GIL is released.
template <class T> static vector<T> snapshot(const Array<T>& input) {
    if (input.ndim() != 1) throw py::value_error("Expected a one-dimensional array");
    vector<T> values(input.size());
    if (!values.empty()) std::memcpy(values.data(), input.data(), input.nbytes());
    return values;
}

// Only the forward pass is parallel. Reconstruction uses the portable code.
static Array<double> forward(Array<int> offsets, Array<int> heads, Array<double> costs,
                             const vector<int>& base, int threads) {
    const auto start = snapshot(offsets);
    const auto to = snapshot(heads);
    const auto cost = snapshot(costs);
    if (offsets.size() < 2 || offsets.size() > 50000001 || heads.size() != costs.size()
        || start[0] != 0 || start.back() != heads.size()
        || base.empty() || base.size() > 24 || threads < 1 || threads > 8)
        throw py::value_error("Invalid DP dimensions or thread count");
    const int n = static_cast<int>(offsets.size()) - 1;
    const int count = 1 << base.size();
    if (count > 50000000 / (n + 1) || base.size() > static_cast<size_t>(n))
        throw py::value_error("DP label limit exceeded");
    for (int t : base)
        if (t < 0 || t >= n) throw py::value_error("Invalid terminal index");
    for (int i = 0; i < n; ++i)
        if (start[i] > start[i + 1]) throw py::value_error("Invalid CSR offsets");
    for (int j = 0; j < heads.size(); ++j)
        if (to[j] < 0 || to[j] >= n || !(cost[j] >= 0))
            throw py::value_error("Invalid arc or negative cost");

    Array<double> table({count, n});
    double* labels = table.mutable_data();
    py::gil_scoped_release release;
    std::fill_n(labels, n, 0.0);
    vector<vector<int>> layers(base.size() + 1);
    for (int mask = 1; mask < count; ++mask) {
        int bits = 0;
        for (int s = mask; s; s &= s - 1) ++bits;
        layers[bits].push_back(mask);
    }

    for (const auto& layer : layers) {
        const int jobs = std::min<int>(threads, layer.size());
        auto worker = [&](int lane) {
            using Entry = std::pair<double, int>;
            std::priority_queue<Entry, vector<Entry>, std::greater<Entry>> heap;
            for (size_t i = lane; i < layer.size(); i += jobs) {
                const int mask = layer[i];
                double* row = labels + mask * n;
                std::fill_n(row, n, std::numeric_limits<double>::infinity());
                const int rest = mask & (mask - 1);
                for (int s = rest; s; s = (s - 1) & rest) {
                    const double* left = labels + s * n;
                    const double* right = labels + (mask ^ s) * n;
                    for (int v = 0; v < n; ++v)
                        row[v] = std::min(row[v], left[v] + right[v]);
                }

                auto relax = [&](int u, int scanned) {
                    for (int j = start[u]; j < start[u + 1]; ++j) {
                        const int v = to[j];
                        const double candidate = row[u] + cost[j];
                        if (candidate < row[v]) {
                            row[v] = candidate;
                            if (v < scanned) heap.emplace(candidate, v);
                        }
                    }
                };
                if (!rest) {
                    // Singleton masks occur in base-terminal order.
                    row[base[i]] = 0;
                    heap.emplace(0, base[i]);
                } else {
                    // Scan every seed once. Only improvements to already scanned
                    // vertices need to be propagated by the Dijkstra heap.
                    for (int u = 0; u < n; ++u) relax(u, u);
                }
                while (!heap.empty()) {
                    const auto [distance, u] = heap.top();
                    heap.pop();
                    if (distance == row[u]) relax(u, n);
                }
            }
        };
        // Every proper subset belongs to an earlier, fully joined layer.
        parallel(jobs, worker);
    }
    return table;
}

// Each model arc has an independent forward/reverse residual pair (e, e ^ 1).
// The graph is fixed across all sinks in a single separation round.
using Cuts = vector<vector<int>>;
static vector<std::optional<Cuts>> cuts(
    int n, const vector<int>& tails, const vector<int>& heads, const vector<int>& capacities,
    int source, const vector<int>& sinks, const vector<double>& required, int scale,
    bool back, int nested, int threads) {
    if (source < 0 || source >= n || tails.size() != heads.size()
        || tails.size() != capacities.size() || tails.size() > INT_MAX / 2
        || sinks.size() != required.size() || sinks.size() > INT_MAX
        || threads < 1 || threads > 8 || scale < 1 || nested < 0 || nested == INT_MAX)
        throw std::invalid_argument("Invalid separation dimensions");
    for (int t : sinks)
        if (t < 0 || t >= n || t == source) throw std::invalid_argument("Invalid sink");
    for (double demand : required)
        if (!std::isfinite(demand)) throw std::invalid_argument("Invalid demand");
    vector<vector<int>> adj(n);
    vector<int> to(2 * tails.size());
    for (size_t i = 0; i < tails.size(); ++i) {
        const int u = tails[i], v = heads[i];
        if (u < 0 || u >= n || v < 0 || v >= n || capacities[i] < 0)
            throw std::invalid_argument("Invalid arc or negative capacity");
        adj[u].push_back(2 * i);
        adj[v].push_back(2 * i + 1);
        to[2 * i] = v;
        to[2 * i + 1] = u;
    }

    vector<std::optional<Cuts>> result(sinks.size());
    const int jobs = std::min<int>(threads, sinks.size());
    parallel(jobs, [&](int lane) {
        vector<int> queue(n), parent(n), residual(to.size()), cap;
        auto search = [&](int start, int target, bool reverse) {
            std::fill(parent.begin(), parent.end(), -1);
            parent[start] = -2;
            queue[0] = start;
            int end = 1;
            for (int i = 0; i < end; ++i) {
                for (int e : adj[queue[i]]) {
                    int v = to[e];
                    if (parent[v] != -1 || !residual[e ^ reverse]) continue;
                    parent[v] = e;
                    if (v == target) return true;
                    queue[end++] = v;
                }
            }
            return false;
        };
        auto crossing = [&](bool reverse) {
            vector<int> arcs;
            for (size_t i = 0; i < tails.size(); ++i) {
                const bool tail_seen = parent[tails[i]] != -1;
                const bool head_seen = parent[heads[i]] != -1;
                if (tail_seen != reverse && head_seen == reverse)
                    arcs.push_back(i);
            }
            return arcs;
        };

        for (size_t i = lane; i < sinks.size(); i += jobs) {
            const int sink = sinks[i];
            cap = capacities;
            result[i].emplace();
            for (int round = 0; round <= nested; ++round) {
                for (size_t j = 0; j < cap.size(); ++j) {
                    residual[2 * j] = cap[j];
                    residual[2 * j + 1] = 0;
                }
                // Stop as soon as the demand is certified. An unsuccessful BFS
                // leaves exactly the source side of the minimum cut in parent.
                long long flow = 0;
                int paths = 0;
                while (double(flow) / scale < required[i] && search(source, sink, false)) {
                    // shortcut: many augmentations favor SciPy's Dinic algorithm.
                    if (++paths > 32) {
                        result[i].reset();
                        break;
                    }
                    int amount = INT_MAX;
                    for (int v = sink; v != source; v = to[parent[v] ^ 1])
                        amount = std::min(amount, residual[parent[v]]);
                    for (int v = sink; v != source; v = to[parent[v] ^ 1]) {
                        residual[parent[v]] -= amount;
                        residual[parent[v] ^ 1] += amount;
                    }
                    flow += amount;
                }
                if (!result[i] || double(flow) / scale >= required[i]) break;
                auto front = crossing(false);
                for (int e : front) cap[e] = std::max(cap[e], scale);
                const bool empty = front.empty();
                result[i]->push_back(std::move(front));
                if (!round && back) {
                    search(sink, -1, true);
                    result[i]->push_back(crossing(true));
                }
                if (empty) break;
            }
        }
    });
    return result;
}

// Match the Python heap's insertion order even when max_settle cuts a tie.
using Neighbor = std::pair<int, double>;
static vector<vector<int>> long_edges(const vector<vector<Neighbor>>& adj,
                                      int max_settle, double eps, int threads) {
    if (adj.size() > INT_MAX || threads < 1 || threads > 8 || max_settle < 0)
        throw std::invalid_argument("Invalid long-edge dimensions");
    for (const auto& row : adj)
        for (auto [v, cost] : row)
            if (v < 0 || size_t(v) >= adj.size() || !(cost >= 0))
                throw std::invalid_argument("Invalid arc or negative cost");

    vector<vector<int>> result(adj.size());
    const int jobs = std::min<int>(threads, adj.size());
    parallel(jobs, [&](int lane) {
        const double inf = std::numeric_limits<double>::infinity();
        vector<double> dist(adj.size(), inf);
        vector<int> touched;
        vector<Neighbor> pending;
        using Entry = std::tuple<double, size_t, int>;
        for (size_t s = lane; s < adj.size(); s += jobs) {
            pending = adj[s];
            std::sort(pending.begin(), pending.end(),
                      [](auto a, auto b) { return a.second < b.second; });
            std::priority_queue<Entry, vector<Entry>, std::greater<Entry>> heap;
            size_t sequence = 0;
            dist[s] = 0;
            touched.push_back(s);
            heap.emplace(0, sequence, s);
            int settled = 0;
            while (!heap.empty() && settled < max_settle) {
                const auto [d, order, x] = heap.top();
                heap.pop();
                if (d > dist[x]) continue;
                while (!pending.empty() && dist[pending.back().first] < pending.back().second - eps)
                    pending.pop_back();
                if (pending.empty()) break;
                const double limit = pending.back().second - eps;
                if (d >= limit) break;
                ++settled;
                for (auto [y, cost] : adj[x]) {
                    if (d + cost < limit && d + cost < dist[y]) {
                        if (dist[y] == inf) touched.push_back(y);
                        dist[y] = d + cost;
                        heap.emplace(dist[y], ++sequence, y);
                    }
                }
            }
            for (auto [v, cost] : adj[s])
                if (dist[v] < cost - eps) result[s].push_back(v);
            for (int v : touched) dist[v] = inf;
            touched.clear();
        }
    });
    return result;
}

PYBIND11_MODULE(_steinerpy_native, module) {
    module.def("forward", &forward);
    module.def("cuts", &cuts, py::call_guard<py::gil_scoped_release>());
    module.def("long_edges", &long_edges, py::call_guard<py::gil_scoped_release>());
}
