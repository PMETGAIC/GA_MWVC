#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <iterator>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <random>

static std::mt19937 rng(std::random_device{}());

// ============================ METRICS ====================================
class PerformanceMetrics {
    struct RunResult { double time; int best_fitness; };
    std::vector<RunResult> history;

public:
    void log(double time, int best_fitness) {
        history.push_back({time, best_fitness});
    }

    void printReport() const {
        double avg_time = 0, avg_fit = 0;
        int best_overall = INT_MAX;

        for (const auto& r : history) {
            avg_time += r.time;
            avg_fit += r.best_fitness;
            if (r.best_fitness < best_overall) best_overall = r.best_fitness;
        }

        std::cout << "\n--- TEST REPORT (" << history.size() << " runs) ---" << std::endl;
        std::cout << "Avg Time: " << avg_time / history.size() << "s" << std::endl;
        std::cout << "Avg Fitness: " << avg_fit / history.size() << std::endl;
        std::cout << "Best Overall Fitness: " << best_overall << std::endl;
    }
};
// ============================ DATA STRUCTURE ===========================
class Graph {
    private:
        int n = 0;
        int row_size = 0;
        std::vector<int> w;
        std::vector<uint64_t> adj; // Bit-masking storage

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
            
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    int val;
                    in >> val;
                    if (val) adj[i * row_size + (j / 64)] |= (1ULL << (j % 64));
                }
            }
            return true;
        }
    
        inline bool hasEdge(int i, int j) const {
            return (adj[i * row_size + (j / 64)] >> (j % 64)) & 1ULL;
        }

        void plotGraph() const {
            if (!n) { std::cout << "Grafo vuoto.\n"; return; }
            for (int i = 0; i < n; ++i) {
                std::cout << "V" << i << " [W: " << w[i] << "] -> ";
                bool e = false;
                for (int j = 0; j < n; ++j) {
                    if (hasEdge(i, j)) { std::cout << j << " "; e = true; }
                }
                std::cout << (e ? "\n" : "Nessun arco\n");
            }
        }
    
        bool isValid(const std::vector<bool>& cover) const {
            for (int i = 0; i < n; ++i) {
                if (cover[i]) continue;
                for (int b = 0; b < row_size; ++b) {
                    uint64_t row_bits = adj[i * row_size + b]; 
                    for (int bit = 0; bit < 64 && (b * 64 + bit) < n; ++bit) {
                        if ((row_bits & (1ULL << bit)) && !cover[b * 64 + bit]) return false;
                    }
                }
            }
            return true;
        }

        int getN() const { return n; }
        const std::vector<int>& getWeights() const { return w; }
        int getDegree(int i) const {
            int degree = 0;
            for (int b = 0; b < row_size; ++b) {
                degree += __builtin_popcountll(adj[i * row_size + b]);
            }
            return degree;
        }
};
// =======================================================================
class Solution {
    public:
        std::vector<bool> genes;
        int fitness = 0;
        bool operator<(const Solution& o) const {return fitness < o.fitness; }
};

class GA_Hybrid{
    private:
        int n, pop_size;
        double mut_rate;
        std::vector<Solution> pop;
        Solution bestSolution;
        std::vector<int> sorted_indices; // &/W
        std::vector<int> history;
        std::vector<int> history_std; 
    
    public:
        GA_Hybrid(const Graph& g, int p, double m) : n(g.getN()), pop_size(p), mut_rate(m) {
            bestSolution.fitness = INT_MAX;
            const auto& w = g.getWeights();
            sorted_indices.resize(n);
            for(int i=0; i<n; ++i) sorted_indices[i] = i;
            
            std::sort(sorted_indices.begin(), sorted_indices.end(), [&](int a, int b) {
                return (double)g.getDegree(a)/w[a] > (double)g.getDegree(b)/w[b];
            });
        }
        void setPop(std::vector<Solution> p) { 
            pop = p; 
            bestSolution.fitness = INT_MAX;
            for(const auto& s : pop) {
                if(s.fitness < bestSolution.fitness) bestSolution = s;
            }
            history.clear();
        }
        
        int getBestFitness(){return bestSolution.fitness;}

        const Solution& select(int k = 2) {
            int best_idx = -1;
            int best_fitness = INT_MAX;
            std::uniform_int_distribution<int> dist(0, pop_size - 1);

            for (int i = 0; i < k; ++i) {
                int candidate_idx = dist(rng);
                if (pop[candidate_idx].fitness < best_fitness) {
                    best_fitness = pop[candidate_idx].fitness;
                    best_idx = candidate_idx;
                }
            }
            return pop[best_idx];
        }

        Solution crossover(const Solution& p1, const Solution& p2, const Graph&) {
            Solution child;
            child.genes.resize(n);
            std::bernoulli_distribution dist(0.5);
            for(int i = 0; i < n; ++i) {
                child.genes[i] = dist(rng) ? p1.genes[i] : p2.genes[i];
            }
            return child;
        }

        void mutate(Solution& s, const Graph&) {
            std::bernoulli_distribution dist(mut_rate);
            for(int i = 0; i < n; ++i) {
                if(dist(rng)) s.genes[i] = !s.genes[i];
            }
        }

        void repair(Solution& s, const Graph& g) {
            const auto& w = g.getWeights();
            std::vector<int> nodes(n);
            std::iota(nodes.begin(), nodes.end(), 0);
            std::shuffle(nodes.begin(), nodes.end(), rng);

            std::uniform_int_distribution<int> dist100(1, 100);
            std::bernoulli_distribution dist50(0.5);

            for(int i : nodes) {
                if (s.genes[i]) continue; 
                for(int j = 0; j < n; ++j) {
                    if(!g.hasEdge(i, j) || s.genes[j]) continue;
                    
                    if((dist100(rng) <= 80) ? (w[i] < w[j]) : dist50(rng)) 
                        s.genes[i] = true;
                    else 
                        s.genes[j] = true;
                        
                    if(s.genes[i]) break; 
                }
            }
        }

        void localSearch(Solution& s, const Graph& g) {
            std::vector<int> indices = sorted_indices;
            std::uniform_int_distribution<int> dist100(1, 100);
            
            if(dist100(rng) <= 30) {
                std::shuffle(indices.begin(), indices.end(), rng);
            }

            for(int idx : indices) {
                if(!s.genes[idx]) continue;
                
                bool can_remove = true;
                for(int j = 0; j < n; ++j) {
                    if(g.hasEdge(idx, j) && !s.genes[j]) {
                        can_remove = false;
                        break;
                    }
                }
                
                if(can_remove) {
                    s.genes[idx] = false;
                }
            }
        }

        void step(const Graph& g){
            std::vector<Solution> next;
            next.reserve(pop_size);
            next.push_back(bestSolution);

            while (next.size() < pop_size) {

                auto p1 = select();
                auto p2 = select();
                Solution child = crossover(p1, p2, g);
                mutate(child, g);
                repair(child, g);
                localSearch(child, g);
                evaluate(child, g);

                if(child<bestSolution) bestSolution = child;
                next.push_back(std::move(child));
            }
            pop = std::move(next);
            double mean = std::accumulate(pop.begin(), pop.end(), 0.0, [](double a, auto& s){ return a + s.fitness; }) / pop_size;
            double var = std::accumulate(pop.begin(), pop.end(), 0.0, [m=mean](double a, auto& s){ return a + (s.fitness - m) * (s.fitness - m); }) / pop_size;
            history_std.push_back(var);
            history.push_back(bestSolution.fitness);
        }

        void saveHistory(const std::string& filename) {
            std::ofstream out(filename);
            out << "Gen,BestFitness,StdDev\n"; 
            for(size_t i = 0; i < history.size(); ++i) {
                out << i << "," << history[i] << "," << history_std[i] << "\n";
            }
        }

};

void initPopulation(GA_Hybrid& ga, const Graph& g, int n, int pop_size) {
    std::vector<Solution> pop(pop_size);
    for(auto& s : pop) {
        s.genes.resize(n, false); 
        for(int i = 0; i < n; ++i) s.genes[i] = (rand() % 100 < 80);
        
        ga.repair(s, g); // Garantisce la validità (Vertex Cover)
        ga.evaluate(s, g); // Calcola la fitness iniziale
    }
    ga.setPop(pop);
}
void runBenchmark(GA_Hybrid& ga, const Graph& g, int pop_size, int generations, int N) {
    PerformanceMetrics metrics;

    for (int n = 1; n <= N; ++n) { 
        initPopulation(ga, g, g.getN(), pop_size); 
        
        auto start = std::chrono::high_resolution_clock::now();
        for(int i = 0; i < generations; ++i) ga.step(g);
        auto end = std::chrono::high_resolution_clock::now();
        
        double elapsed = std::chrono::duration<double>(end - start).count();
        metrics.log(elapsed, ga.getBestFitness());
        
        std::cout << "Run " << n << "/" << N << " | Fitness: " << ga.getBestFitness() << std::endl;
    }
    
    metrics.printReport();
}

int main(int argc, char* argv[]) {
    if (argc < 7) return 1;

    Graph g(argv[1]);
    int pop_size = std::stoi(argv[2]);
    double mut_rate = std::stod(argv[3]);
    int generations = std::stoi(argv[4]);
    int iterations = std::stoi(argv[5]);
    std::string out_path = argv[6];

    GA_Hybrid ga(g, pop_size, mut_rate);
    runBenchmark(ga, g, pop_size, generations, iterations); 
    
    ga.saveHistory(out_path);
    return 0;
}