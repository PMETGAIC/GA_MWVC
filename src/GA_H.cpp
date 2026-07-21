#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <iterator>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <chrono>
#include <numeric>
#include <random>
#include <cstring>
#include <cmath>

static std::mt19937 rng(std::random_device{}());

class PerformanceMetrics {
    struct RunResult { 
        double time; 
        int best_fitness; 
        long long val_for_best; 
    };
    std::vector<RunResult> history;

public:
    void log(double time, int fitness, long long val_for_best) { 
        history.push_back({time, fitness, val_for_best}); 
    }

    void printReport() const {
        if (history.empty()) return;

        double avg_t = 0, avg_f = 0, std_f = 0, avg_v = 0;
        int best = INT_MAX, runs = history.size();
        long long best_v = 0;

        for (const auto& r : history) {
            avg_t += r.time; 
            avg_f += r.best_fitness; 
            avg_v += r.val_for_best;
            if (r.best_fitness < best) {
                best = r.best_fitness;
                best_v = r.val_for_best;
            }
        }

        avg_t /= runs; 
        avg_f /= runs; 
        avg_v /= runs;

        for (const auto& r : history) {
            std_f += (r.best_fitness - avg_f) * (r.best_fitness - avg_f);
        }

        std::cout << "STATS:" << best << "," 
                  << avg_f << "," 
                  << std::sqrt(std_f / runs) << "," 
                  << avg_t << "," 
                  << best_v << "," 
                  << avg_v << "\n";
    }
};

class Graph {
    int n = 0, row_size = 0;
    std::vector<int> w;
    std::vector<uint64_t> adj; 

public:
    Graph() = default;
    explicit Graph(const std::string& f) { readGraph(f); }

    bool readGraph(const std::string& f) {
        std::ifstream in(f);
        if (!(in >> n)) return false;

        w.resize(n);
        std::copy_n(std::istream_iterator<int>(in), n, w.begin());

        row_size = (n + 63) / 64;
        adj.assign(n * row_size, 0);

        for (int i = 0, v; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (in >> v && v) {
                    adj[i * row_size + (j / 64)] |= (1ULL << (j % 64));
                }
            }
        }
        return true;
    }

    int getRowSize() const { return row_size; }
    uint64_t getAdjBlock(int i, int b) const { return adj[i * row_size + b]; }
    int getN() const { return n; }
    const std::vector<int>& getWeights() const { return w; }
    
    int getDegree(int i) const {
        int d = 0;
        for (int b = 0; b < row_size; ++b) {
            d += __builtin_popcountll(adj[i * row_size + b]);
        }
        return d;
    }
};

struct Solution {
    std::vector<uint8_t> genes;
    int fitness = 0;
    
    bool operator<(const Solution& o) const { 
        return fitness < o.fitness; 
    }
};

class GA_Hybrid {
    int n, pop_size, current_gen = 0, stagnated_gens = 0, tourney_size;
    double mut_rate, cross_rate, elitism_rate;
    long long isValid_calls = 0, val_for_best = 0;
    
    std::vector<Solution> pop;
    Solution bestSolution;
    std::vector<int> sorted_indices, history, tabu_time, to_add;
    std::vector<double> history_std, cross_prob;
    std::vector<uint64_t> cover;

public:
    GA_Hybrid(const Graph& g, int p, double m, double cr, int ts, double er) 
        : n(g.getN()), pop_size(p), mut_rate(m), cross_rate(cr), 
          tourney_size(ts), elitism_rate(er) {
        
        bestSolution.fitness = INT_MAX;
        const auto& w = g.getWeights();
        
        sorted_indices.resize(n);
        std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](int a, int b) {
            return (double)g.getDegree(a) / w[a] > (double)g.getDegree(b) / w[b];
        });
        
        cover.resize(g.getRowSize(), 0);
        tabu_time.resize(n, 0);
        to_add.reserve(n);
        cross_prob.resize(n);
        
        for (int i = 0; i < n; ++i) {
            double ratio = (double)g.getDegree(i) / w[i];
            cross_prob[i] = ratio / (ratio + 1.0);
        }
    }

    bool isValid(const Solution& s, const Graph& g) {
        isValid_calls++;
        for (int i = 0; i < g.getN(); ++i) {
            if (s.genes[i]) continue;
            for (int b = 0; b < g.getRowSize(); ++b) {
                uint64_t adj = g.getAdjBlock(i, b);
                while (adj) {
                    int bit = __builtin_ctzll(adj);
                    if (!s.genes[b * 64 + bit]) return false;
                    adj &= ~(1ULL << bit);
                }
            }
        }
        return true;
    }

    void setPop(std::vector<Solution> p, const Graph& g) { 
        pop = std::move(p); 
        bestSolution.fitness = INT_MAX;
        
        for (const auto& s : pop) {
            isValid(s, g);
            if (s < bestSolution) {
                bestSolution = s;
                val_for_best = isValid_calls;
            }
        }
        history.clear(); 
        history_std.clear();
        current_gen = 0;
        stagnated_gens = 0;
    }

    int getBestFitness() const { return bestSolution.fitness; }
    long long getValForBest() const { return val_for_best; }

    const Solution& select(int k) {
        int best_idx = -1, best_fit = INT_MAX;
        std::uniform_int_distribution<int> dist(0, pop_size - 1);
        
        for (int i = 0; i < k; ++i) {
            int c = dist(rng);
            if (pop[c].fitness < best_fit) { 
                best_fit = pop[c].fitness; 
                best_idx = c; 
            }
        }
        return pop[best_idx];
    }

    Solution crossover(const Solution& p1, const Solution& p2, const Graph& g) {
        Solution child; 
        child.genes.resize(n, 0); 
        child.fitness = 0;
        
        std::uniform_real_distribution<double> r01(0.0, 1.0);
        const auto& w = g.getWeights();
        
        for (int i = 0; i < n; ++i) {
            if ((p1.genes[i] && p2.genes[i]) || 
                ((p1.genes[i] || p2.genes[i]) && r01(rng) < cross_prob[i])) {
                child.genes[i] = 1; 
                child.fitness += w[i];
            }
        }
        return child;
    }

    void mutate(Solution& s, const Graph& g) {
        if (mut_rate <= 0.0) return;
        
        std::geometric_distribution<int> jump(mut_rate);
        const auto& w = g.getWeights();
        
        for (int idx = jump(rng); idx < n; idx += jump(rng) + 1) {
            s.genes[idx] ^= 1;
            s.fitness += s.genes[idx] ? w[idx] : -w[idx];
        }
    }

    void repair(Solution& s, const Graph& g) {
        const int r_size = g.getRowSize();
        const auto& w = g.getWeights();
        std::fill(cover.begin(), cover.end(), 0);
        
        for (int i = 0; i < n; ++i) {
            if (s.genes[i]) cover[i / 64] |= (1ULL << (i % 64));
        }
            
        std::vector<int> nodes(n); 
        std::iota(nodes.begin(), nodes.end(), 0);
        std::shuffle(nodes.begin(), nodes.end(), rng);
        
        std::uniform_int_distribution<int> d100(1, 100);
        std::bernoulli_distribution d50(0.5);
        
        for (int i : nodes) {
            if (s.genes[i]) continue;
            for (int b = 0; b < r_size; ++b) {
                uint64_t unc = g.getAdjBlock(i, b) & ~cover[b];
                while (unc) {
                    int bit = __builtin_ctzll(unc);
                    int j = b * 64 + bit;
                    
                    bool condition = (d100(rng) <= 80) ? (w[i] < w[j]) : d50(rng);
                    if (condition) {
                        s.genes[i] = 1; 
                        s.fitness += w[i];
                        cover[i / 64] |= (1ULL << (i % 64)); 
                        unc = 0; 
                        break;
                    } else {
                        s.genes[j] = 1; 
                        s.fitness += w[j];
                        cover[b] |= (1ULL << bit); 
                        unc &= ~(1ULL << bit); 
                    }
                }
                if (s.genes[i]) break; 
            }
        }
    }

    void localSearch(Solution& s, const Graph& g, int max_steps) {
        const int r_size = g.getRowSize(); 
        const auto& w = g.getWeights();
        double temp = 0.5 * std::pow(0.99, current_gen);
        
        std::fill(cover.begin(), cover.end(), 0);
        std::fill(tabu_time.begin(), tabu_time.end(), 0);
        
        for (int i = 0; i < n; ++i) {
            if (s.genes[i]) cover[i / 64] |= (1ULL << (i % 64));
        }
            
        auto indices = sorted_indices;
        std::uniform_int_distribution<int> d100(1, 100), dNode(0, n - 1), dTabu(3, 7);
        std::uniform_real_distribution<double> r01(0.0, 1.0);
        
        if (d100(rng) <= 30) std::shuffle(indices.begin(), indices.end(), rng);
        
        for (int idx : indices) {
            if (!s.genes[idx]) continue;
            bool can_rm = true;
            for (int b = 0; b < r_size; ++b) {
                uint64_t self_mask = (idx / 64 == b) ? (1ULL << (idx % 64)) : 0ULL;
                if (g.getAdjBlock(idx, b) & ~(cover[b] & ~self_mask)) {
                    can_rm = false; 
                    break;
                }
            }
            if (can_rm) { 
                s.genes[idx] = 0; 
                s.fitness -= w[idx]; 
                cover[idx / 64] &= ~(1ULL << (idx % 64)); 
            }
        }
        
        for (int step = 0; step < max_steps; ++step) {
            int u = dNode(rng);
            if (!s.genes[u] || tabu_time[u] > step) continue;
            
            int delta = -w[u]; 
            to_add.clear();
            
            for (int b = 0; b < r_size; ++b) {
                uint64_t unc = g.getAdjBlock(u, b) & ~cover[b];
                while (unc) {
                    int bit = __builtin_ctzll(unc);
                    int v = b * 64 + bit;
                    to_add.push_back(v); 
                    delta += w[v]; 
                    unc &= ~(1ULL << bit);
                }
            }
            
            if (delta < 0 || r01(rng) < temp) {
                s.genes[u] = 0; 
                s.fitness += delta; 
                cover[u / 64] &= ~(1ULL << (u % 64));
                for (int v : to_add) {
                    s.genes[v] = 1; 
                    cover[v / 64] |= (1ULL << (v % 64));
                    tabu_time[v] = step + dTabu(rng); 
                }
            }
        }
    }

    int getHammingDistance(const std::vector<uint8_t>& g1, const std::vector<uint8_t>& g2) const {
        int dist = 0; 
        size_t i = 0, sz = g1.size();
        
        for (; i + 8 <= sz; i += 8) {
            uint64_t v1, v2; 
            std::memcpy(&v1, g1.data() + i, 8); 
            std::memcpy(&v2, g2.data() + i, 8);
            dist += __builtin_popcountll(v1 ^ v2);
        }
        for (; i < sz; ++i) {
            dist += (g1[i] ^ g2[i]);
        }
        return dist;
    }

    void step(const Graph& g, int tot_gens) {
        current_gen++;
        int min_d = std::max(1, (int)((n / 50.0) * (1.0 - (double)current_gen / tot_gens)));
        bool improved = false;
        
        std::sort(pop.begin(), pop.end());
        int elite_count = std::min(pop_size - 1, (int)(pop_size * elitism_rate));
        std::uniform_real_distribution<double> r01(0.0, 1.0);
        
        for (int iter = 0; iter < pop_size; ++iter) {
            const auto& p1 = select(tourney_size); 
            const Solution* p2 = &select(tourney_size);
            
            for (int i = 0; i < 3; ++i) { 
                const auto& cand = select(tourney_size);
                if (getHammingDistance(p1.genes, cand.genes) > (n / 20) && cand.fitness < p2->fitness) {
                    p2 = &cand;
                }
            }
            
            Solution child = r01(rng) < cross_rate ? crossover(p1, *p2, g) : p1;
            mutate(child, g); 
            repair(child, g); 
            localSearch(child, g, tot_gens);
            
            isValid(child, g);

            if (child < bestSolution) { 
                bestSolution = child; 
                val_for_best = isValid_calls;
                improved = true; 
            }
            
            int worst = elite_count; 
            bool diverse = true;
            for (int i = 0; i < pop_size; ++i) {
                if (getHammingDistance(pop[i].genes, child.genes) < min_d) { 
                    diverse = false; 
                    break; 
                }
                if (i >= elite_count && pop[i].fitness > pop[worst].fitness) worst = i;
            }
            if (diverse && worst < pop_size && child.fitness < pop[worst].fitness) {
                pop[worst] = child;
            }
        }
        
        improved ? stagnated_gens = 0 : stagnated_gens++;
        
        if (stagnated_gens > tot_gens / 5) {
            stagnated_gens = 0;
            std::uniform_int_distribution<int> r_bit(0, 1);
            for (int i = pop_size / 10; i < pop_size; ++i) { 
                pop[i].fitness = 0;
                for (int j = 0; j < n; ++j) {
                    pop[i].genes[j] = r_bit(rng);
                    if (pop[i].genes[j]) pop[i].fitness += g.getWeights()[j];
                }
                repair(pop[i], g);
            }
        }
        
        double mean = std::accumulate(pop.begin(), pop.end(), 0.0, [](double a, const auto& s){ 
            return a + s.fitness; 
        }) / pop_size;
        
        double var = std::accumulate(pop.begin(), pop.end(), 0.0, [m=mean](double a, const auto& s){ 
            return a + (s.fitness - m) * (s.fitness - m); 
        }) / pop_size;
        
        history_std.push_back(std::sqrt(var)); 
        history.push_back(bestSolution.fitness);
    }

    void saveHistory(const std::string& fn) const {
        std::ofstream out(fn);
        out << "Gen,BestFitness,StdDev\n"; 
        for (size_t i = 0; i < history.size(); ++i) {
            out << i << "," << history[i] << "," << history_std[i] << "\n";
        }
    }
};

void runBenchmark(const Graph& g, int pop_size, double mut_rate, double cross_rate, 
                  int tourney_size, double elitism_rate, int gens, int N, const std::string& out) {
    PerformanceMetrics metrics;
    
    for (int n = 1; n <= N; ++n) { 
        GA_Hybrid ga(g, pop_size, mut_rate, cross_rate, tourney_size, elitism_rate);
        std::vector<Solution> pop(pop_size);
        std::uniform_real_distribution<double> r01(0.0, 1.0);
        
        for (auto& s : pop) {
            s.genes.assign(g.getN(), 0); 
            s.fitness = 0;
            for (int i = 0; i < g.getN(); ++i) {
                if (r01(rng) < std::min(0.95, 0.3 + 0.5 * ((double)g.getDegree(i) / g.getWeights()[i]))) {
                    s.genes[i] = 1; 
                    s.fitness += g.getWeights()[i];
                }
            }
            ga.repair(s, g); 
        }
        
        ga.setPop(std::move(pop), g);
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < gens; ++i) {
            ga.step(g, gens);
        }
        
        double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start
        ).count();
        
        metrics.log(elapsed, ga.getBestFitness(), ga.getValForBest());
        std::cout << "Run " << n << "/" << N 
                  << " | Fitness: " << ga.getBestFitness() << "\n";
        
        if (n == 1 && !out.empty()) ga.saveHistory(out);
    }
    metrics.printReport();
}

int main(int argc, char* argv[]) {
    if (argc < 10) {
        std::cerr << "Usage: " << argv[0] 
                  << " <graph> <pop_size> <mut_rate> <cross_rate> <tourney_size> <elitism_rate> <gens> <runs> <out_csv>\n";
        return 1;
    }
    
    Graph g(argv[1]);
    runBenchmark(
        g, std::stoi(argv[2]), std::stod(argv[3]), std::stod(argv[4]), 
        std::stoi(argv[5]), std::stod(argv[6]), std::stoi(argv[7]), 
        std::stoi(argv[8]), argv[9]
    ); 
    
    return 0;
}