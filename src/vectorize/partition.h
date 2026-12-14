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
#ifndef VECTORIZE_PARTITION_H
#define VECTORIZE_PARTITION_H

#include <stdint.h>

/* Key of a node. Two nodes have the same key if their expressions have the
   same structure and read from the same arrays. */
typedef struct
{
    uint64_t sig;     /* the structure: atoms and shapes, but no data */
    uint64_t sources; /* the arrays that the index nodes read from */
} Node_key;

/* A list of items split into groups. A group has one item, which is left
   alone, or at least VECTORIZE_MIN_GROUP items, which are merged into one
   node. Defined in partition.c. */
typedef struct Partition Partition;

/* Groups items whose order must be kept (hstack args, constraints). At least
   VECTORIZE_MIN_GROUP neighbours with the same sig form a group. Every other
   item is a group of its own. */
Partition *new_partition_fixed_order(const Node_key *keys, int n);

/* Groups items that may be reordered (terms of a sum). Items with the same key
   form a group. Groups that are too small are pooled with others of the same
   sig, and what is still too small is split into single items. For
   cos(x[0]) + exp(x[0]) + cos(x[1]) + exp(x[1]) + ... the groups are the cos
   terms and the exp terms. Groups are ordered by their first item. In a pooled
   group, items with the same sources are neighbours. */
Partition *new_partition_free_order(const Node_key *keys, int n);

void free_partition(Partition *partition);

/* Returns the number of groups. */
int partition_n_groups(const Partition *partition);

/* Returns the items of group g, as indices into keys, and their number in
   n_items. Owned by the partition. */
const int *partition_group(const Partition *partition, int g, int *n_items);

#endif /* VECTORIZE_PARTITION_H */
