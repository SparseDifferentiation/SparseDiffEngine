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
#ifndef VECTORIZE_SNAPSHOT_H
#define VECTORIZE_SNAPSHOT_H

#include "expr.h"
#include "grouping.h"

/* defined in snapshot.c */
typedef struct Graph_snapshot Graph_snapshot;

/* Retains every node. Uses expr->pass_id as scratch and resets it to 0. */
Graph_snapshot *new_graph_snapshot(expr **roots, int n_roots);
void free_graph_snapshot(Graph_snapshot *snapshot);

/* Returns the number of nodes in the graph */
int snapshot_n_nodes(const Graph_snapshot *snapshot);

/* Returns the node whose identification number is 'id' */
expr *snapshot_node(const Graph_snapshot *snapshot, int id);

/* Returns the id of the i-th root. */
int snapshot_root_id(const Graph_snapshot *snapshot, int i);

/* Returns the key of a node: equal for nodes whose expressions have the same
   structure and read from the same arrays. Used to group nodes to merge. */
Node_key snapshot_key(const Graph_snapshot *snapshot, int id);

/* Child slots of a node: the args of an hstack, else left and right. A slot
   can be NULL. */
int n_child_slots(const expr *node);
expr **child_slot(expr *node, int i);

/* Ids of the node's children at the time of the snapshot, one per child slot
   (0 for an empty slot). */
const int *snapshot_child_ids(const Graph_snapshot *snapshot, int id);

/* Ids of the terms of the add chain headed by node id, left to right, or NULL
   if the node does not head a chain. An add is part of its parent's chain if
   that parent is an add and is its only parent. Caller frees with sp_free. */
int *snapshot_chain_term_ids(const Graph_snapshot *snapshot, int id, int *n_terms);

#endif /* VECTORIZE_SNAPSHOT_H */
