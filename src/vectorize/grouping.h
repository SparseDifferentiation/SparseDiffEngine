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
#ifndef VECTORIZE_GROUPING_H
#define VECTORIZE_GROUPING_H

#include <stdint.h>

/* Key of a node: nodes that look alike have equal keys. */
typedef struct
{
    uint64_t sig;     /* atoms and shapes of the subtree, but no data */
    uint64_t sources; /* the arrays that the subtree's index nodes read from */
} Node_key;

/* A partition of n items into groups, in output order. A group has one item
   (leave it alone) or at least VECTORIZE_MIN_GROUP items (merge them into
   one). Opaque: only grouping.c looks inside. */
typedef struct Grouping Grouping;

/* Items whose order must be kept (hstack args, constraints): neighbours with
   equal sig form a group. */
Grouping *new_grouping_fixed_order(const Node_key *keys, int n);

/* Items that may be reordered (terms of a sum): items with equal keys form a
   group, and the leftovers with equal sig are pooled into one. Groups are
   ordered by their first item. Within a group, items with equal sources are
   neighbours. */
Grouping *new_grouping_free_order(const Node_key *keys, int n);

void free_grouping(Grouping *grouping);

int grouping_n_groups(const Grouping *grouping);

/* Indices (into keys) of the items of group g, in output order. */
const int *grouping_group(const Grouping *grouping, int g, int *size);

#endif /* VECTORIZE_GROUPING_H */
