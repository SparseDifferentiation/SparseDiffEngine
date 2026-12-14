/*
 * Copyright 2026 Daniel Cederberg and William Zhang
 *
 * This file is part of the SparseDiffEngine project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef VECTORIZE_GRAPH_H
#define VECTORIZE_GRAPH_H

#include "expr.h"
#include <stdint.h>

/* defined in graph.c */
typedef struct Graph Graph;

/* Retains every node. Uses expr->pass_id as scratch and resets it to 0. Nodes
   are numbered from 1, children before parents: the roots are walked in order,
   and the child slots of a node from last to first. */
Graph *new_graph(expr **roots, int n_roots);
void free_graph(Graph *graph);

/* Returns the number of nodes in the graph. */
int graph_n_nodes(const Graph *graph);

/* Returns the node whose identification number is 'id'. */
expr *graph_node(const Graph *graph, int id);

/* Returns the id of the i-th root. */
int graph_root_id(const Graph *graph, int i);

/* Returns the sig of a node: a hash of the structure of its expression (the
   atoms and shapes, but no data). cos(x[0]) and cos(x[7]) have the same sig. */
uint64_t graph_sig(const Graph *graph, int id);

/* Returns the sources of a node: a hash of the arrays that its expression
   reads from. cos(x[0]) and cos(y[0]) have the same sig but not the same
   sources. */
uint64_t graph_sources(const Graph *graph, int id);

/* Returns the ids of the node's original children, one per child slot, and
   their number in n_children. The id is 0 for an empty slot. Owned by the
   graph. */
const int *graph_child_ids(const Graph *graph, int id, int *n_children);

/* Returns the ids of the terms of the sum that starts at node 'id', from left
   to right, and their number in n_terms. For ((a + b) + c) + d, the terms of
   the outermost add are a, b, c and d. Returns NULL if the node is not an add,
   or is an inner add of such a sum. An add with several parents starts a sum
   of its own, where every child slot that holds it and every place it has in
   the roots counts as a parent. Owned by the graph. */
const int *graph_sum_term_ids(const Graph *graph, int id, int *n_terms);

#endif /* VECTORIZE_GRAPH_H */
