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
#include <cmath>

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
        for (int i = 0; i < n; ++i) in >> w[i];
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

    const Solution& select(int current_tourney, std::uniform_int_distribution<int>& dist) {
        int best_idx = dist(rng);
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

    void mutate_swap(Solution& s, double current_mut_rate) {
        int num_mut = std::binomial_distribution<int>(n, current_mut_rate)(rng);
        std::uniform_int_distribution<int> d_idx(0, n - 1);
        for (int i = 0; i < num_mut; ++i) {
            int idx1 = d_idx(rng), idx2 = d_idx(rng);
            int b1 = idx1 / 64, b2 = idx2 / 64;
            bool bit1 = (s.genes[b1] >> (idx1 % 64)) & 1;
            bool bit2 = (s.genes[b2] >> (idx2 % 64)) & 1;
            if (bit1 != bit2) {
                s.genes[b1] ^= (1ULL << (idx1 % 64));
                s.genes[b2] ^= (1ULL << (idx2 % 64));
            }
        }
    }

    //
    void mutate_bitflip(Solution& s, double current_mut_rate) {
        int num_mut = std::binomial_distribution<int>(n, current_mut_rate)(rng);
        std::uniform_int_distribution<int> d_idx(0, n - 1);
        for (int i = 0; i < num_mut; ++i) {
            int idx = d_idx(rng);
            s.genes[idx / 64] ^= (1ULL << (idx % 64));
        }
    }

    void mutate(Solution& s, const Graph& g, double current_mut_rate) {
        if (current_mut_rate <= 0.0) return;
        std::geometric_distribution<int> jump(current_mut_rate);
        const auto& w = g.getWeights();
        int idx = jump(rng);
        while (idx < n) {
            int block = idx / 64;
            int bit = idx % 64;
            bool is_set = (s.genes[block] >> bit) & 1;
            
            s.genes[block] ^= (1ULL << bit);
            
            idx += jump(rng) + 1;
        }
    }
    // testati ma non validi quanto gli swap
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
                    if (r_mut(rng) < 0.10) {
                        int b_idx = j / 64;
                        pop[i].genes[b_idx] ^= (1ULL << (j % 64));
                    }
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
        double current_cross = cross_rate * (1.0 - 0.5 * progress); 
        int elites = std::max(1, (int)(pop_size * (elitism_rate + 0.08 * progress))); 

        std::vector<Solution> next_pop = pop;
        std::uniform_real_distribution<double> r01(0.0, 1.0);
        std::uniform_int_distribution<int> d_pop(0, pop_size - 1);
        int window = std::min(pop_size, current_tourney * 2);

        for (int iter = 0; iter < pop_size; ++iter) {
            auto child = select(current_tourney, d_pop); 
            if (r01(rng) < current_cross) child = crossover(child, select(current_tourney, d_pop));
            mutate_swap(child, current_mut);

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
    const std::vector<Solution>& getPop() const { return pop; }
};

void runBenchmark(const Graph& g, int p, double m, double c, int t, double e, int total_gens, int runs, const std::string& hist_file, bool early_stop) {
    if (g.getN() <= 0) return;
    int n = g.getN();
    int num_islands = 4;
    int pop_per_island = std::max(30, p / num_islands);
    int mig_interval = 40; 

    std::ofstream hist_out;
    if (!hist_file.empty()) {
        hist_out.open(hist_file);
        hist_out << "Gen,BestFitness,StdDev\n";
    }

    std::vector<std::future<void>> futures;
    std::mutex run_mtx;
    std::vector<double> run_weights, run_times;
    std::vector<int> run_violations;
    run_weights.reserve(runs);
    run_times.reserve(runs);
    run_violations.reserve(runs);

    for (int n_run = 1; n_run <= runs; ++n_run) { 
        futures.push_back(std::async(std::launch::async, [&, n_run]() {
            auto start = std::chrono::high_resolution_clock::now();
            std::vector<GA> islands;
            islands.reserve(num_islands);
            for (int i = 0; i < num_islands; ++i) {
                islands.emplace_back(g, pop_per_island, m, c, t, e);
            }

            int current_gen = 0;
            int global_stag_gens = 0;
            Solution run_best;
            run_best.violations = INT_MAX;
            run_best.weight = LLONG_MAX;

            while (current_gen < total_gens) {
                int steps = std::min(mig_interval, total_gens - current_gen);
                
                for (int s = 0; s < steps; ++s) {
                    int gen_to_log = current_gen + s;
                    
                    std::vector<std::thread> threads;
                    for (int i = 0; i < num_islands; ++i) {
                        threads.emplace_back([&islands, i, &g, gen_to_log, total_gens]() {
                            islands[i].step(g, gen_to_log, total_gens);
                        });
                    }
                    for (auto& th : threads) th.join();

                    Solution current_best = islands[0].getBestSolution();
                    for (int i = 1; i < num_islands; ++i) {
                        if (islands[i].getBestSolution() < current_best) {
                            current_best = islands[i].getBestSolution();
                        }
                    }

                    if (n_run == 1 && hist_out.is_open()) {
                        std::lock_guard<std::mutex> lock(run_mtx);
                        
                        double mean_w = 0;
                        size_t total_pop_size = 0;
                        for (const auto& isl : islands) {
                            for (const auto& sol : isl.getPop()) {
                                mean_w += sol.weight;
                                total_pop_size++;
                            }
                        }
                        
                        mean_w /= total_pop_size > 0 ? total_pop_size : 1;
                        double sq_sum = 0;
                        const auto& pop_ref = islands[0].getPop();
                        for (const auto& sol : pop_ref) {
                            sq_sum += (sol.weight - mean_w) * (sol.weight - mean_w);
                        }
                        double std_dev = std::sqrt(sq_sum / (pop_ref.empty() ? 1 : pop_ref.size()));

                        hist_out << gen_to_log << "," << current_best.weight << "," << std_dev << "\n";
                    }
                }

                std::vector<Solution> migrants;
                for (int i = 0; i < num_islands; ++i) migrants.push_back(islands[i].getBestSolution());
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
            std::lock_guard<std::mutex> lock(run_mtx);
            run_weights.push_back((double)best.weight);
            run_times.push_back(elapsed);
            run_violations.push_back(best.violations);
        }));
    }

    for (auto& f : futures) f.get();
    if (hist_out.is_open()) hist_out.close();

    double best_w = *std::min_element(run_weights.begin(), run_weights.end());
    double avg_w = 0, avg_time = 0;
    int best_v = *std::min_element(run_violations.begin(), run_violations.end());
    double avg_v = 0;

    for (size_t i = 0; i < run_weights.size(); ++i) {
        avg_w += run_weights[i];
        avg_time += run_times[i];
        avg_v += run_violations[i];
    }
    avg_w /= runs;
    avg_time /= runs;
    avg_v /= runs;

    double sq_w = 0;
    for (double w : run_weights) sq_w += (w - avg_w) * (w - avg_w);
    
    std::cout << "STATS:" << best_w << "," << avg_w << "," << std::sqrt(sq_w / runs) << "," << avg_time << "," << best_v << "," << avg_v << "\n";
}

int main(int argc, char* argv[]) {
    if (argc < 9) return 1;
    Graph g(argv[1]);
    int runs = std::stoi(argv[2]);
    int p = std::stoi(argv[3]);
    double m = std::stod(argv[4]);
    double c = std::stod(argv[5]);
    int t = std::stoi(argv[6]);
    double e = std::stod(argv[7]);
    int gens = std::stoi(argv[8]);
    
    std::string hist = (argc > 9) ? argv[9] : "";
    bool early_stop = false;
    if (argc > 10) {
        std::string es_str = argv[10];
        early_stop = (es_str == "1" || es_str == "true");
    }

    runBenchmark(g, p, m, c, t, e, gens, runs, hist, early_stop);
    return 0;
}
