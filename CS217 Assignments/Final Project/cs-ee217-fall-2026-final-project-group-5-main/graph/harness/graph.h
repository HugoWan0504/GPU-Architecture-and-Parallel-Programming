// Breadth-first search interface. Owned by the course staff; do not modify.
// The nightly build replaces this directory with the official copy.
#pragma once
#include <cstdint>

// One directed edge, from src to dst.
struct Edge {
    int32_t src;
    int32_t dst;
};

// Problem size.
struct Problem {
    int n;      // number of vertices, numbered 0 .. n - 1
    int64_t m;  // number of edges
    int nsrc;   // number of source vertices
};

// Result for one source.
struct Summary {
    int32_t reached;    // number of vertices with level >= 0 (the source included)
    int32_t max_level;  // largest level of any vertex (0 if only the source is reached)
};

// Implemented in src/. All arrays live in host memory.
//   edges:   m directed edges, in no particular order. 0 <= src, dst < n, src != dst,
//            and each (src, dst) pair appears at most once. A vertex may have no edges.
//   sources: nsrc source vertices, 0 <= sources[k] < n. The same vertex may appear more
//            than once.
//   level:   nsrc * n levels; level[k * n + v] is the result for source k and vertex v.
//   summary: nsrc summaries; summary[k] is the result for source k.
//
// For every source s = sources[k], independently of the other sources:
//
//   level[k * n + v] = the number of edges on a shortest directed path from s to v,
//                      following edges from src to dst;
//                      0 for v == s, and -1 if there is no path from s to v.
//   summary[k].reached   = number of v with level[k * n + v] >= 0
//   summary[k].max_level = maximum of level[k * n + v] over all v
//
// These values are unique, so the result must match exactly (see verify.cpp).
void bfs(const Problem& p, const Edge* edges, const int32_t* sources, int32_t* level, Summary* summary);
