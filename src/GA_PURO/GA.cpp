#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <chrono>
#include <random>
#include <thread>
#include <future>
#include <mutex>

static thread_local std::mt19937 rng(std::random_device{}());
std::mutex cout_mtx;

class Graph {
    int n = 0, row_size = 0;
    std::vector<int> w;
    std::vector<uint64_t> adj; 
public:
    explicit Graph(const std::string& f) {
        std::ifstream in(f);
        if (!(in >> n) || n <= 0) return;
        w.resize(n, 0);
        for (int i = 0; i < n; ++i) {
            if (!(in >> w[i])) break;
        }
        row_size = (n + 63) / 64;
        adj.assign(n * row_size, 0);
        for (int i = 0, v; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (in >> v && v) adj[i * row_size + (j / 64)] |= (1ULL << (j % 64));
            }
        }
    }
    int getRowSize() const { return row_size; }
    uint64_t getAdjBlock(int i, int b) const { return adj[i * row_size + b]; }
    int getN() const { return n; }
    const std::vector<int>& getWeights() const { return w; }
};

struct Solution {
    std::vector<uint64_t> genes;
    long long weight = 0;
    int violations = 0;
    bool operator<(const Solution& o) const { 
        if (violations != o.violations) return violations < o.violations;
        return weight < o.weight; 
    }
};

class GA {
    int n, row_size, pop_size, tourney_size, stag_count = 0;
    double mut_rate, cross_rate, elitism_rate;
    std::vector<Solution> pop;
    Solution bestSolution, lastBest;
    
    void evaluate(Solution& s, const Graph& g) {
        s.weight = 0;
        s.violations = 0;
        const auto& w = g.getWeights();
        for (int i = 0; i < n; ++i) {
            if ((s.genes[i / 64] >> (i % 64)) & 1) {
                s.weight += w[i];
            } else {
                int b_start = i / 64;
                uint64_t mask = (i % 64 == 63) ? 0 : ~((1ULL << ((i % 64) + 1)) - 1);
                s.violations += __builtin_popcountll(g.getAdjBlock(i, b_start) & mask & ~s.genes[b_start]);
                for (int b = b_start + 1; b < row_size; ++b) {
                    s.violations += __builtin_popcountll(g.getAdjBlock(i, b) & ~s.genes[b]);
                }
            }
        }
    }

    const Solution& select(int current_tourney) {
        int best_idx = std::uniform_int_distribution<int>(0, pop_size - 1)(rng);
        std::uniform_int_distribution<int> dist(0, pop_size - 1);
        for (int i = 1; i < current_tourney; ++i) {
            int c = dist(rng);
            if (pop[c] < pop[best_idx]) best_idx = c;
        }
        return pop[best_idx];
    }

    Solution crossover(const Solution& p1, const Solution& p2) {
        Solution child; 
        child.genes.resize(row_size); 
        std::uniform_int_distribution<uint64_t> d64;
        bool p1_better = p1 < p2;
        for (int i = 0; i < row_size; ++i) {
            uint64_t m1 = d64(rng), m2 = d64(rng);
            uint64_t m = p1_better ? (m1 | m2) : (m1 & m2); 
            child.genes[i] = (p1.genes[i] & m) | (p2.genes[i] & ~m);
        }
        return child;
    }

    void mutate(Solution& s, double current_mut_rate) {
        int num_mut = std::binomial_distribution<int>(n, current_mut_rate)(rng);
        std::uniform_int_distribution<int> d_idx(0, n - 1);
        for (int i = 0; i < num_mut; ++i) {
            int idx = d_idx(rng);
            s.genes[idx / 64] ^= (1ULL << (idx % 64));
        }
    }

public:
    GA(const Graph& g, int p, double m, double cr, int ts, double er) 
        : n(g.getN()), row_size(g.getRowSize()), pop_size(p), tourney_size(ts), 
          mut_rate(m), cross_rate(cr), elitism_rate(er) {
        
        pop.resize(pop_size);
        bestSolution.violations = INT_MAX;
        bestSolution.weight = LLONG_MAX;
        std::uniform_int_distribution<uint64_t> r64;
        
        for (int i = 0; i < pop_size; ++i) {
            pop[i].genes.resize(row_size);
            for (int j = 0; j < row_size; ++j) pop[i].genes[j] = r64(rng);
            if (n % 64 != 0) pop[i].genes.back() &= (1ULL << (n % 64)) - 1;
            evaluate(pop[i], g);
            if (pop[i] < bestSolution) bestSolution = pop[i];
        }
        lastBest = bestSolution;
    }

    void step(const Graph& g, int current_gen, int total_gens) {
        if (pop.empty()) return;

        if (bestSolution < lastBest) {
            lastBest = bestSolution;
            stag_count = 0;
        } else {
            stag_count++;
        }

        if (stag_count > total_gens / 12) {
            std::uniform_real_distribution<double> r_mut(0.0, 1.0);
            for (int i = 1; i < pop_size; ++i) {
                pop[i].genes = bestSolution.genes;
                for (int j = 0; j < n; ++j) {
                    if (r_mut(rng) < 0.10) pop[i].genes[j / 64] ^= (1ULL << (j % 64));
                }
                evaluate(pop[i], g);
            }
            std::sort(pop.begin(), pop.end());
            stag_count = 0;
            return; 
        }

        double progress = (double)current_gen / total_gens;
        int current_tourney = tourney_size + (int)(4.0 * progress);
        double current_mut = mut_rate * (1.0 - 0.9 * progress); 
        int elites = std::max(1, (int)(pop_size * (elitism_rate + 0.08 * progress))); 

        std::vector<Solution> next_pop = pop;
        std::uniform_real_distribution<double> r01(0.0, 1.0);
        std::uniform_int_distribution<int> d_pop(0, pop_size - 1);
        int window = std::min(pop_size, current_tourney * 2);

        for (int iter = 0; iter < pop_size; ++iter) {
            auto child = select(current_tourney);
            if (r01(rng) < cross_rate) child = crossover(child, select(current_tourney));
            mutate(child, current_mut);
            evaluate(child, g);
            
            int closest = 0, min_d = INT_MAX;
            for (int i = 0; i < window; ++i) {
                int idx = d_pop(rng);
                int d = 0;
                for (int b = 0; b < row_size; ++b) {
                    d += __builtin_popcountll(child.genes[b] ^ next_pop[idx].genes[b]);
                }
                if (d < min_d) { min_d = d; closest = idx; }
            }
            if (child < next_pop[closest]) next_pop[closest] = child;
            if (child < bestSolution) bestSolution = child;
        }
        
        std::sort(next_pop.begin(), next_pop.end());
        for (int i = 0; i < elites; ++i) next_pop[pop_size - 1 - i] = pop[i];
        std::sort(next_pop.begin(), next_pop.end());
        pop = std::move(next_pop);
    }

    void inject(const std::vector<Solution>& migrants) {
        std::sort(pop.begin(), pop.end());
        int idx = pop_size - 1;
        for (const auto& m : migrants) {
            if (idx >= 0 && m < pop[idx]) pop[idx--] = m;
        }
    }

    Solution getBestSolution() const { return bestSolution; }
};

void runBenchmark(const Graph& g, int runs) {
    if (g.getN() <= 0) return;
    
    int n = g.getN();
    int num_islands = 4;
    int total_pop = std::min(600, 100 + n / 2);
    int pop_per_island = std::max(30, total_pop / num_islands);
    double mut_rate = 1.0 / n;
    double cross_rate = 0.90;
    int tourney_size = 2;
    double elitism_rate = 0.02;
    int total_gens = std::min(10000, 1000 + n * 5);
    int mig_interval = 40; 

    std::cout << "--- COMPUTED PARAMETERS ---\n"
              << "Nodes: " << n << " | Total Gens: " << total_gens << "\n"
              << "Islands: " << num_islands << " | Pop per island: " << pop_per_island << "\n"
              << "Base Mut Rate: " << mut_rate << " | Cross Rate: " << cross_rate << "\n"
              << "Base Tourney: " << tourney_size << " | Max Tourney: " << tourney_size + 4 << "\n"
              << "Base Elitism: " << elitism_rate << " | Mig Interval: " << mig_interval << "\n"
              << "---------------------------\n";

    std::vector<std::future<void>> futures;

    for (int n_run = 1; n_run <= runs; ++n_run) { 
        futures.push_back(std::async(std::launch::async, [&g, n_run, runs, num_islands, pop_per_island, mut_rate, cross_rate, tourney_size, elitism_rate, total_gens, mig_interval]() {
            auto start = std::chrono::high_resolution_clock::now();
            std::vector<GA> islands;
            islands.reserve(num_islands);
            
            for (int i = 0; i < num_islands; ++i) {
                islands.emplace_back(g, pop_per_island, mut_rate, cross_rate, tourney_size, elitism_rate);
            }

            int current_gen = 0;
            while (current_gen < total_gens) {
                int steps = std::min(mig_interval, total_gens - current_gen);
                std::vector<std::thread> threads;
                
                for (int i = 0; i < num_islands; ++i) {
                    threads.emplace_back([&islands, i, &g, current_gen, steps, total_gens]() {
                        for (int s = 0; s < steps; ++s) islands[i].step(g, current_gen + s, total_gens);
                    });
                }
                for (auto& t : threads) t.join();

                std::vector<Solution> migrants;
                for (int i = 0; i < num_islands; ++i) {
                    migrants.push_back(islands[i].getBestSolution());
                }
                for (int i = 0; i < num_islands; ++i) {
                    std::vector<Solution> incoming;
                    for (int j = 0; j < num_islands; ++j) {
                        if (i != j) incoming.push_back(migrants[j]);
                    }
                    islands[i].inject(incoming);
                }
                current_gen += steps;
            }

            Solution best;
            best.violations = INT_MAX;
            best.weight = LLONG_MAX;
            for (const auto& isl : islands) {
                if (isl.getBestSolution() < best) best = isl.getBestSolution();
            }

            double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
            
            std::lock_guard<std::mutex> lock(cout_mtx);
            std::cout << "Run " << n_run << "/" << runs << " | Time: " << elapsed 
                      << "s | Violations: " << best.violations << " | Weight: " << best.weight << "\n";
        }));
    }

    for (auto& f : futures) f.get();
}

int main(int argc, char* argv[]) {
    if (argc < 3) return 1;
    Graph g(argv[1]);
    runBenchmark(g, std::stoi(argv[2])); 
    return 0;
}