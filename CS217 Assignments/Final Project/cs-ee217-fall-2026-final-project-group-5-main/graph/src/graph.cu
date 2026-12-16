// Breadth-first search from several sources on a directed graph.
#include "../harness/cuda_check.h"
#include "../harness/graph.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

// A vertex and the position of its outgoing edges in the adjacency list.
struct Node {
    long long first;   // index of the first outgoing edge
    long long degree;  // number of outgoing edges
};

static int blocks_for(long long n) { return (int)((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK); }

// Visits the neighbours of every vertex in the frontier.
__global__ void expand(const Node* nodes, const long long* adj, char* frontier, char* next, const char* visited,
                       int* cost, long long n) {
    long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n && frontier[v]) {
        frontier[v] = 0;
        for (long long e = nodes[v].first; e < nodes[v].first + nodes[v].degree; e++) {
            long long w = adj[e];
            if (!visited[w]) {
                cost[w] = cost[v] + 1;
                next[w] = 1;
            }
        }
    }
}

// Makes the newly reached vertices the next frontier.
__global__ void advance(char* frontier, char* next, char* visited, int* changed, long long n) {
    long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n && next[v]) {
        frontier[v] = 1;
        visited[v] = 1;
        next[v] = 0;
        *changed = 1;
    }
}

// Groups the edges by their source vertex.
static void build_adjacency(const Problem& p, const Edge* edges, std::vector<Node>& nodes,
                            std::vector<long long>& adj) {
    long long n = p.n, m = p.m;
    nodes.assign(n, Node{0, 0});
    for (long long e = 0; e < m; e++) nodes[edges[e].src].degree++;
    long long pos = 0;
    for (long long v = 0; v < n; v++) {
        nodes[v].first = pos;
        pos += nodes[v].degree;
    }
    std::vector<long long> filled(n, 0);
    adj.resize(m);
    for (long long e = 0; e < m; e++) {
        long long v = edges[e].src;
        adj[nodes[v].first + filled[v]] = edges[e].dst;
        filled[v]++;
    }
}

void bfs(const Problem& p, const Edge* edges, const int32_t* sources, int32_t* level, Summary* summary) {
    long long n = p.n, m = p.m;
    std::vector<Node> nodes;
    std::vector<long long> adj;
    build_adjacency(p, edges, nodes, adj);

    for (int k = 0; k < p.nsrc; k++) {
        std::vector<char> frontier(n, 0), visited(n, 0);
        std::vector<int> cost(n, -1);
        int s = sources[k];
        frontier[s] = 1;
        visited[s] = 1;
        cost[s] = 0;

        Node* d_nodes;
        long long* d_adj;
        char *d_frontier, *d_next, *d_visited;
        int* d_cost;
        CUDA_CHECK(cudaMalloc(&d_nodes, n * sizeof(Node)));
        CUDA_CHECK(cudaMalloc(&d_adj, m * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_frontier, n));
        CUDA_CHECK(cudaMalloc(&d_next, n));
        CUDA_CHECK(cudaMalloc(&d_visited, n));
        CUDA_CHECK(cudaMalloc(&d_cost, n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_nodes, nodes.data(), n * sizeof(Node), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_adj, adj.data(), m * sizeof(long long), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_frontier, frontier.data(), n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_visited, visited.data(), n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cost, cost.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_next, 0, n));

        int changed;
        do {
            changed = 0;
            int* d_changed;
            CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(int), cudaMemcpyHostToDevice));
            expand<<<blocks_for(n), THREADS_PER_BLOCK>>>(d_nodes, d_adj, d_frontier, d_next, d_visited, d_cost, n);
            CUDA_CHECK(cudaDeviceSynchronize());
            advance<<<blocks_for(n), THREADS_PER_BLOCK>>>(d_frontier, d_next, d_visited, d_changed, n);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_changed));
        } while (changed);

        CUDA_CHECK(cudaMemcpy(cost.data(), d_cost, n * sizeof(int), cudaMemcpyDeviceToHost));
        Summary sum = {0, 0};
        for (long long v = 0; v < n; v++) {
            level[k * n + v] = cost[v];
            if (cost[v] >= 0) {
                sum.reached++;
                if (cost[v] > sum.max_level) sum.max_level = cost[v];
            }
        }
        summary[k] = sum;

        CUDA_CHECK(cudaFree(d_nodes));
        CUDA_CHECK(cudaFree(d_adj));
        CUDA_CHECK(cudaFree(d_frontier));
        CUDA_CHECK(cudaFree(d_next));
        CUDA_CHECK(cudaFree(d_visited));
        CUDA_CHECK(cudaFree(d_cost));
    }
}
