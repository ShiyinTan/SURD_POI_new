// Conditional destination features. Python supplies either a historical snapshot
// or an offline Train-only index. The query is the last observed prefix row.
// Coordinates are on the unit sphere. Times are local civil seconds.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <unordered_map>
#include <vector>
using namespace std;
namespace py = pybind11;
using I = int64_t;
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Point = array<double, 3>;
using Cell = array<int, 3>;
using Counts = unordered_map<int, int>;
// The packed order is part of the weight format. Ranges are inclusive.
// 0..31 venue, graph, category, prefix and time-of-day statistics
// 32..47 personal visits and transitions, 48..63 personal trip ends
// 64..79 conditional shares, 80..99 temporal and geographic kernels
// 100..111 venue activity windows, 112..133 personal periodicity
// 134..159 trip duration, revisits, synchronized moves and graph ratios
using Feature = array<float, 160>;
int get(const Counts &m, int k) {
    auto v = m.find(k);
    return v == m.end() ? 0 : v->second;
}
double distance(Point a, Point b) {
    double x = 0;
    for (int k = 0; k < 3; k++)
        x += (a[k] - b[k]) * (a[k] - b[k]);
    return 6371 * sqrt(x);
}
Cell cell(Point x) {
    return {int(floor(x[0] * 30000)), int(floor(x[1] * 30000)), int(floor(x[2] * 30000))};
}
double hour(I t) { return (t % 86400) / 3600.; }
double diff(I a, I b) {
    double d = abs(hour(a) - hour(b));
    return min(d, 24 - d);
}
int weekday(I t) { return (t / 86400 + 3) % 7; }
struct Event {
    I t;
    int u, p, c, slot;
    Point loc;
};
struct Class {
    int cat = -1, occ = 0, arrive = 0, stop = 0, depart = 0, start = 0;
    Point xyz = {NAN, NAN, NAN};
    Counts pair, ends, reverse, co, to_cat;
    vector<I> times;
    vector<I> stop_times;
    unordered_map<int, vector<I>> dest;
    vector<int> visitors;

    vector<std::pair<I, int>> moves;
    array<int, 24> clock{}, dep{};
};
struct Category {
    int occ = 0, stop = 0;
    Counts next, out;
};
class Kernel {
    vector<Event> tape;
    vector<Class> item;
    vector<Category> cat;
    vector<vector<int>> person;
    vector<char> terminal;
    vector<vector<int>> context;
    vector<char> fitted;
    map<Cell, vector<int>> geo;
    vector<int> frequent;
    int n;
    // State for short, strictly historical snapshots. The original constructor
    // remains the reference for offline and long-interval fits.
    vector<int> ordered, first_geo, last_category;
    size_t visible = 0, expired = 0;
    I last_cut = -1;
    bool incremental = false;

    template<class T> static void put(vector<T>& dst, T value) {
        dst.insert(upper_bound(dst.begin(), dst.end(), value), value);
    }

    void set_end(int i, bool on) {
        if (terminal[i] == on) return;
        terminal[i] = on;
        const auto &e = tape[i];
        if (!e.slot) return;
        const auto &a = tape[i - 1];
        auto &v = item[e.p];
        if (on) put(v.stop_times, a.t);
        else {
            auto it = lower_bound(v.stop_times.begin(), v.stop_times.end(), a.t);
            if (it == v.stop_times.end() || *it != a.t) throw logic_error("Missing trip end");
            v.stop_times.erase(it);
        }
        int change = on ? 1 : -1;
        v.stop += change;
        item[a.p].ends[e.p] += change;
        cat[e.c].stop += change;
    }

    void observe(int i) {
        const auto &e = tape[i];
        auto &v = item[e.p];
        if (fitted[i] || (e.slot && !fitted[i - 1])) throw logic_error("Invalid event order");
        fitted[i] = true;
        if (e.p < n) put(person[e.u], i);
        put(v.times, e.t);
        auto user = lower_bound(v.visitors.begin(), v.visitors.end(), e.u);
        if (user == v.visitors.end() || *user != e.u) v.visitors.insert(user, e.u);
        // Match the reference index's first coordinate and last category in tape order.
        if (i < first_geo[e.p] && isfinite(e.loc[0])) {
            if (isfinite(v.xyz[0])) {
                auto &old = geo[cell(v.xyz)];
                old.erase(remove(old.begin(), old.end(), e.p), old.end());
            }
            first_geo[e.p] = i;
            v.xyz = e.loc;
            geo[cell(v.xyz)].push_back(e.p);
        }
        if (i > last_category[e.p]) {
            last_category[e.p] = i;
            v.cat = e.c;
        }
        v.occ++;
        cat[e.c].occ++;
        v.clock[int(hour(e.t))]++;
        if (!e.slot) {
            v.start++;
            return;
        }
        set_end(i - 1, false);
        const auto &a = tape[i - 1];
        auto &src = item[a.p];
        v.arrive++;
        src.depart++;
        src.pair[e.p]++;
        v.reverse[a.p]++;
        v.dep[int(hour(a.t))]++;
        src.to_cat[e.c]++;
        cat[a.c].next[e.p]++;
        cat[a.c].out[e.c]++;
        put(src.dest[e.p], a.t);
        put(src.moves, make_pair(a.t, e.p));
        for (int j = i - e.slot; j < i; j++) {
            item[tape[j].p].co[e.p]++;
            v.co[tape[j].p]++;
        }
    }

  public:
    Kernel(Array<I> events, Array<double> loc, Array<I> fit, Array<I> ends, int npoi) : n(npoi) {
        auto a = events.unchecked<2>();
        auto g = loc.unchecked<2>();
        auto rows = fit.unchecked<1>();
        auto stop = ends.unchecked<1>();
        int m = a.shape(0);
        if (m == 0 || n < 1 || n > m || a.shape(1) != 5 || g.shape(0) != m || g.shape(1) != 3 ||
            stop.size() != m)
            throw invalid_argument("Bad kernel dimensions");
        int nu = 0, nc = 0, np = n;
        for (int i = 0; i < m; i++) {
            int u = a(i, 1), p = a(i, 2), c = a(i, 3), s = a(i, 4);
            if (a(i, 0) < 0 || min({u, p, c, s}) < 0 || max({u, p, c}) >= m || s > i ||
                (s && (tape.back().slot + 1 != s || tape.back().u != u || tape.back().t > a(i, 0))))
                throw invalid_argument("Invalid event");
            tape.push_back({a(i, 0), u, p, c, s, {g(i, 0), g(i, 1), g(i, 2)}});
            nu = max(nu, u + 1);
            nc = max(nc, c + 1);
            np = max(np, p + 1);
        }
        terminal.resize(m);
        fitted.resize(m);
        context.resize(nu);
        person.resize(nu);
        cat.resize(nc);
        item.resize(np);
        for (int z = 0; z < rows.size(); z++) {
            int i = rows(z);
            const auto &e = tape.at(i);
            auto &v = item[e.p];
            if (fitted[i] || (e.slot && !fitted[i - 1]))
                throw invalid_argument("Incomplete fitted prefix");
            if (e.p < n)
                person[e.u].push_back(i);
            fitted[i] = true;
            v.times.push_back(e.t);
            v.visitors.push_back(e.u);
            terminal[i] = stop(i) != 0;
            if (!isfinite(v.xyz[0]) && isfinite(e.loc[0])) {
                v.xyz = e.loc;
                geo[cell(v.xyz)].push_back(e.p);
            }
            v.occ++;
            v.cat = e.c;
            cat[e.c].occ++;
            v.clock[int(hour(e.t))]++;
            if (e.slot == 0) {
                v.start++;
                continue;
            }
            const auto &a = tape[i - 1];
            auto &src = item[a.p];
            v.arrive++;
            src.depart++;
            src.pair[e.p]++;
            v.reverse[a.p]++;
            v.dep[int(hour(a.t))]++;
            src.to_cat[e.c]++;
            cat[a.c].next[e.p]++;
            cat[a.c].out[e.c]++;
            src.dest[e.p].push_back(a.t);
            src.moves.emplace_back(a.t, e.p);
            if (terminal[i]) {
                v.stop_times.push_back(a.t);
                v.stop++;
                src.ends[e.p]++;
                cat[e.c].stop++;
            }
            for (int j = i - e.slot; j < i; j++) {
                item[tape[j].p].co[e.p]++;
                v.co[tape[j].p]++;
            }
        }
        for (int i = 0; i < m; i++)
            if (!fitted[i])
                context[tape[i].u].push_back(i);
        for (int p = 0; p < np; p++) {
            auto &v = item[p];
            sort(v.moves.begin(), v.moves.end());
            sort(v.times.begin(), v.times.end());
            sort(v.stop_times.begin(), v.stop_times.end());
            sort(v.visitors.begin(), v.visitors.end());
            v.visitors.erase(unique(v.visitors.begin(), v.visitors.end()), v.visitors.end());
            for (auto &entry : v.dest)
                sort(entry.second.begin(), entry.second.end());
            if (p < n && v.stop >= max(4., double(rows.size()) * .003))
                frequent.push_back(p);
        }
    }
    void advance(I cutoff) {
        if (!incremental) {
            if (find(fitted.begin(), fitted.end(), true) != fitted.end())
                throw invalid_argument("Advance requires an empty initial snapshot");
            first_geo.assign(item.size(), int(tape.size()));
            last_category.assign(item.size(), -1);
            for (int i = 0; i < int(tape.size()); ++i) ordered.push_back(i);
            stable_sort(ordered.begin(), ordered.end(), [&](int i, int j) {
                return tape[i].t < tape[j].t;
            });
            incremental = true;
        }
        if (cutoff < last_cut) throw invalid_argument("Snapshot cannot move backwards");
        last_cut = cutoff;
        while (visible < ordered.size() && tape[ordered[visible]].t < cutoff)
            observe(ordered[visible++]);
        while (expired < visible && tape[ordered[expired]].t + 86400 < cutoff) {
            int i = ordered[expired++];
            // A successor only matters if observed strictly before the cutoff.
            if (i+1 == int(tape.size()) || !fitted[i+1] || !tape[i+1].slot)
                set_end(i, true);
        }
        frequent.clear();
        for (int p = 0; p < n; ++p)
            if (item[p].stop >= max(4., double(visible) * .003)) frequent.push_back(p);
    }

    // Background logits for ALL classes. The learned correction is zero off support.
    py::array_t<float> mass() const {
        py::array_t<float> x(n);
        auto dst = x.mutable_unchecked<1>();
        for (int i = 0; i < n; i++)
            dst(i) = .025 + item[i].stop + .12 * item[i].arrive + .015 * item[i].occ;
        return x;
    }
    py::tuple predict(Array<I> last) const {
        return predict_plus(last, Array<I>(py::array::ShapeContainer{last.size(), py::ssize_t(0)}), false);
    }
    py::tuple predict_plus(Array<I> last, Array<I> extra, bool expanded=true) const {
        auto extra_id = extra.unchecked<2>();
        if (extra_id.shape(0) != last.size()) throw invalid_argument("Bad support rows");
        vector<int> original;
        auto ix = last.unchecked<1>();
        vector<int> ids, groups, pos(item.size(), -1);
        vector<Feature> all;
        for (int r = 0; r < ix.size(); r++) {
            int end = ix(r);
            const auto &a = tape.at(end);
            int start = end - min(49, a.slot), p = a.p, c = a.c;
            auto &src = item[p];
            // In the offline experiment person[] can include later TRAIN events.
            // Outside the fitted set, only this user's strictly older, other
            // trajectories can contribute. The current prefix is handled separately.
            auto mem = person[a.u];
            for (int i : context[a.u]) {
                const auto &e = tape[i];
                if (!fitted[i] && e.p < n && e.t < a.t && i - e.slot != end - a.slot)
                    mem.push_back(i);
            }
            int base = ids.size();
            if (fitted[end])
                throw invalid_argument("Query prefix overlaps fitted rows");
            auto activate = [&](int j) {
                if (j < n && pos[j] == -1) {
                    pos[j] = ids.size();
                    ids.push_back(j);
                }
            };
            for (int i = start; i <= end; i++)
                activate(tape[i].p);
            for (int i : mem)
                activate(tape[i].p);
            for (auto j : frequent)
                activate(j);
            for (auto [j, x] : src.pair)
                if (x >= 4 || src.depart <= 48 || x * 200 >= src.depart)
                    activate(j);
            for (auto [j, x] : src.co)
                if (x >= 9 || src.occ <= 12)
                    activate(j);
            // Transitions made from the same origin close in calendar time.
            auto lo = lower_bound(src.moves.begin(), src.moves.end(), make_pair(a.t - 3600, -1));
            for (auto i = lo; i != src.moves.end() && i->first < a.t + 3600; ++i)
                activate(i->second);
            if (isfinite(a.loc[0])) {
                auto [x, y, z] = cell(a.loc);
                for (int i = x - 1; i <= x + 1; i++)
                    for (int j = y - 1; j <= y + 1; j++)
                        for (int k = z - 1; k <= z + 1; k++) {
                            auto it = geo.find({i, j, k});
                            if (it == geo.end())
                                continue;
                            for (int h : it->second)
                                if (distance(item[h].xyz, a.loc) < .055)
                                    activate(h);
                        }
            }
            original.push_back(ids.size() - base);
            for (int h = 0; h < extra_id.shape(1); ++h) {
                I id = extra_id(r, h);
                if (id < 0 || id >= n) throw invalid_argument("Invalid support ID");
                activate(int(id));
            }
            groups.push_back(ids.size() - base);
            all.resize(ids.size());
            Counts uc, us, ufrom, pre, hist;
            int recent = -1;
            for (int i : mem) {
                hist[tape[i].p]++;
                if (tape[i].t < a.t && (recent < 0 || tape[i].t > tape[recent].t))
                    recent = i;
            }
            double hour0 = hour(a.t);
            double dur = (a.t - tape[start].t) / 3600.;
            double interval = end > start ? (a.t - tape[end - 1].t) / 3600. : 0;
            double maxv = 0, maxstop = 0, tot = 0;
            for (int i = start; i <= end; i++)
                pre[tape[i].p]++;
            // Each prior visit updates the corresponding class directly.
            for (int i : mem) {
                const auto &e = tape[i];
                auto &f = all[pos[e.p]];
                maxv = max(maxv, double(++f[32]));
                uc[e.c]++;
                double gap = abs(double(a.t - e.t)) / 86400.;
                double tod = exp(-diff(e.t, a.t) / 1.4);
                double weight = exp(-gap / 25.);
                f[112] += weight;
                f[113] += weight * tod;
                f[114] += exp(-gap / 3.);
                f[115] += tod;
                f[116] += weight * (weekday(a.t) == weekday(e.t));
                f[117] += weight * (e.slot == 0);
                f[118] += tod * (e.slot == 0);
                f[119] += gap < 1;
                f[120] += gap < 7;
                f[121] = max(f[121], float(1. / (gap + .1)));
                if (!e.slot) {
                    f[33]++;
                    continue;
                }
                const auto &b = tape[i - 1];
                int match = b.p == p, same = b.c == c;
                if (same)
                    ufrom[e.c]++;
                if (b.p < n && pos[b.p] >= 0) {
                    auto &z = all[pos[b.p]];
                    z[34]++;
                    z[35] += e.p == p;
                }
                double dt = diff(a.t, b.t), h = exp(-dt / 1.6);
                double days = abs(double(a.t - b.t)) / 86400.;
                double rec = exp(-days / 28.), near = distance(a.loc, b.loc);
                double geo_sim = isfinite(near) ? 1. / (1. + near) : 0.;
                int week = weekday(a.t) == weekday(b.t),
                    work = (weekday(a.t) < 5) == (weekday(b.t) < 5);
                f[36]++;
                f[37] += match;
                f[38] += same;
                f[39] += h;
                f[40] += rec;
                f[41] += rec * h;
                f[42] += geo_sim;
                f[43] += week;
                f[44] += exp(-diff(e.t, a.t) / 1.8);
                f[45] += get(pre, b.p) > 0;
                f[46] = max(f[46], float(1 / (1 + days)));
                f[47] = max(f[47], float(h));
                double lag = (a.t - e.t) / 86400.;
                f[80] += exp(-days / 4.);
                f[81] += exp(-days / 14.) * h * work;
                f[82] += exp(-abs(days - 7.) / 1.0);
                f[83] += exp(-days / 30.) * match;
                f[84] += exp(-days / 120.) * h * week;
                f[85] += exp(-days / 30.) * same;
                f[86] += h * geo_sim;
                f[87] += exp(-days / 15.) * geo_sim;
                if (lag > 0) {
                    f[88] += exp(-lag / 14.);
                    f[89] = max(f[89], float(1 / (1 + lag)));
                }
                // For online context, infer a stop only after 24 h without
                // another visible visit in that trajectory.
                bool closed = terminal[i];
                if (!fitted[i] && lag > 1.)
                    closed = !(i + 1 < int(tape.size()) && tape[i + 1].t < a.t &&
                               tape[i + 1].slot == e.slot + 1);
                if (!closed)
                    continue;
                double h0 = exp(-dt / .5);
                f[122] += h0;
                f[123] += h0 * rec;
                f[124] += exp(-abs((b.t - tape[i - e.slot].t) / 3600. - dur) / .5);
                f[125] += exp(-abs((b.t - tape[i - e.slot].t) / 3600. - dur) / 2) * h * rec;
                f[126] += get(pre, tape[i - e.slot].p) > 0;
                f[127] += exp(-days / 30.) * h * same;
                f[128] += weight * tod;
                f[129] += weight * work;
                f[130] += h * exp(-days / 14.) * work;
                f[131] += h * exp(-days / 14.) * week;
                f[132] += h * (e.slot == a.slot + 1);
                f[133] += days < 7;
                f[90] += exp(-days / 7.);
                f[91] += exp(-days / 90.) * h;
                f[92] += exp(-days / 120.) * h * work;
                f[93] += exp(-days / 28.) * geo_sim;
                f[94] += exp(-days / 45.) * same;
                f[95] += exp(-days / 60.) * week;
                f[96] += h * geo_sim;
                f[97] += h * match;
                f[98] += exp(-days / 60.) * match;
                f[99] += exp(-days / 10.) * h * week;
                us[e.c]++;
                tot++;
                maxstop = max(maxstop, double(++f[48]));
                f[49] += match;
                f[50] += same;
                f[51] += h;
                f[52] += rec;
                f[53] += geo_sim;
                f[54] += h * rec;
                f[55] += h * same;
                f[56] += h * work;
                f[57] += h * week;
                f[58] += exp(-days / 120.);
                f[59] += e.slot == a.slot + 1;
                f[60] += get(pre, b.p) > 0;
                f[61] += exp(-diff(e.t, a.t) / 2);
                f[62] = max(f[62], float(1 / (1 + days)));
                f[63] = max(f[63], float(geo_sim));
            }
            for (int j = base; j < ids.size(); j++) {
                int dst = ids[j];
                const auto &v = item[dst];
                auto &f = all[j];
                int k = v.cat;
                f[0] = v.occ;
                f[1] = v.stop;
                f[2] = v.start;
                f[3] = v.arrive;
                f[4] = v.depart;
                f[5] = (v.stop + .5) / (v.occ + 1);
                f[6] = src.occ;
                f[7] = src.depart;
                f[8] = get(src.pair, dst);
                f[9] = get(src.ends, dst);
                f[10] = get(src.reverse, dst);
                f[11] = get(src.co, dst);
                f[12] = get(cat[c].next, dst);
                f[13] = get(src.to_cat, k);
                f[14] = get(cat[c].out, k);
                f[15] = k >= 0 ? cat[k].occ : 0;
                f[16] = k >= 0 ? cat[k].stop : 0;
                f[17] = k == c;
                f[18] = p == dst;
                f[19] = get(pre, dst);
                f[20] = dst == tape[start].p;
                f[21] = end - start + 1;
                f[22] = hour(a.t);
                f[23] = weekday(a.t) >= 5;
                f[24] = distance(a.loc, v.xyz) * 10;
                f[25] = distance(tape[start].loc, v.xyz) * 10;
                f[26] = isfinite(v.xyz[0]);
                f[27] = isfinite(a.loc[0]);
                for (int k = -1; k <= 1; k++)
                    f[28] += v.dep[(int(hour(a.t)) + k + 24) % 24];
                for (int k = 0; k <= 3; k++)
                    f[29] += v.clock[(int(hour(a.t)) + k) % 24];
                f[30] = f[28] / (v.arrive + .5);
                f[31] = f[29] / (v.occ + .5);
                f[64] = mem.size();
                f[65] = tot;
                f[66] = get(uc, k);
                f[67] = get(us, k);
                f[68] = get(ufrom, k);
                f[69] = f[32] / (maxv + .1);
                f[70] = f[48] / (maxstop + .1);
                f[71] = f[48] / (v.stop + .1);
                f[72] = f[32] / (v.occ + .1);
                f[73] = f[48] / (f[32] + .1);
                f[74] = f[32] / (mem.size() + .1);
                f[75] = f[8] / (v.occ + .5);
                f[76] = f[9] / (src.depart + .5);
                f[77] = f[12] / (v.occ + .1);
                f[78] = f[48] / (tot + .1);
                f[79] = f[51] / (f[48] + .1);
                auto count_near = [&](const vector<I> &ts, I window) {
                    return upper_bound(ts.begin(), ts.end(), a.t + window) -
                           lower_bound(ts.begin(), ts.end(), a.t - window);
                };
                f[100] = count_near(v.times, 7200);
                f[101] = count_near(v.times, 86400);
                f[102] = count_near(v.times, 86400 * 14);
                f[103] = count_near(v.times, 86400 * 120);
                f[104] = count_near(v.stop_times, 86400 * 30);
                f[105] = count_near(v.stop_times, 86400 * 120);
                f[106] = v.visitors.size();
                f[107] = f[106] / (v.occ + .1);
                auto it = src.dest.find(dst);
                if (it != src.dest.end()) {
                    f[108] = count_near(it->second, 86400 * 14);
                    f[109] = count_near(it->second, 86400 * 120);
                }
                f[110] = isfinite(a.loc[0]) && isfinite(v.xyz[0])
                             ? 1. / (.5 + distance(a.loc, v.xyz))
                             : 0;
                f[111] = f[102] / (v.occ + .1);
                f[134] = dur;
                f[135] = interval;
                f[136] = get(hist, p);
                f[137] = get(uc, c);
                f[138] = get(hist, tape[start].p);
                f[139] = recent >= 0 && dst == tape[recent].p;
                f[140] = recent >= 0 ? distance(v.xyz, tape[recent].loc) : NAN;
                f[141] = hour0 < 5;
                f[142] = hour0 >= 17;
                f[143] = count_near(v.times, 900);
                f[144] = count_near(v.times, 3600 * 6);
                if (it != src.dest.end()) {
                    f[145] = count_near(it->second, 900);
                    f[146] = count_near(it->second, 3600);
                    f[147] = count_near(it->second, 86400 * 2);
                }
                f[148] = get(item[tape[start].p].co, dst);
                f[149] = get(item[tape[start].p].pair, dst);
                f[150] = get(cat[c].out, k) / (.1 + f[15]);
                f[151] = f[16] / (.1 + f[15]);
                f[152] = f[66] / (.1 + mem.size());
                f[153] = f[67] / (.1 + tot);
                f[154] = f[8] / (.5 + src.depart);
                f[155] = f[9] / (.5 + v.stop);
                f[156] = f[11] / (.5 + v.occ);
                f[157] = f[10] / (.5 + v.occ);
                f[158] = get(us, c);
                f[159] = maxstop;
                for (auto &v : f)
                    v = isfinite(v) ? log1p(v) : -1;
                pos[dst] = -1;
            }
        }
        auto output = py::make_tuple(py::array_t<int>(ids.size(), ids.data()),
                              py::array_t<int>(groups.size(), groups.data()),
                              py::array_t<float>({int(all.size()), int(Feature{}.size())},
                                                 all.empty() ? nullptr : all.front().data()));
        if (expanded)
            return py::make_tuple(output, py::array_t<int>(original.size(), original.data()));
        return output;
    }
};
PYBIND11_MODULE(_kernel_field, m) {
    py::class_<Kernel>(m, "Kernel", py::module_local())
        .def(py::init<Array<I>, Array<double>, Array<I>, Array<I>, int>())
        .def("advance", &Kernel::advance)
        .def("mass", &Kernel::mass)
        .def("predict", &Kernel::predict)
        .def("expanded", [](const Kernel &k, Array<I> last, Array<I> extra) {
            return k.predict_plus(last, extra);
        });
}
