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

/* The items 0, ..., n-1 split into groups. Every item is in exactly one group.
   A group has one item or at least VECTORIZE_MIN_GROUP items. Defined in
   partition.c. */
typedef struct Partition Partition;

/* Splits items whose order must be kept. At least VECTORIZE_MIN_GROUP
   neighbours with the same key form a group. Every other item is a group of
   its own. With a minimum of 3, the keys 7 7 7 9 7 give the groups {0, 1, 2},
   {3} and {4}. */
Partition *new_partition_fixed_order(const uint64_t *key, int n);

/* Splits items that may be reordered, in three steps.
   1. Items with the same key and the same subkey form a group, if there are
      at least VECTORIZE_MIN_GROUP of them.
   2. Of the items left, those with the same key are pooled into one group, if
      there are at least VECTORIZE_MIN_GROUP of them.
   3. Every item still left is a group of its own.
   Groups are ordered by their smallest item. The items of a group are in
   increasing order, except in a pooled group, where they are ordered by subkey
   and then by position. With a minimum of 3 and all subkeys equal, the keys
   7 9 7 9 7 9 5 give the groups {0, 2, 4}, {1, 3, 5} and {6}. */
Partition *new_partition_free_order(const uint64_t *key, const uint64_t *subkey,
                                    int n);

void free_partition(Partition *partition);

/* Returns the number of groups. */
int partition_n_groups(const Partition *partition);

/* Returns the items of group g and their number in n_items. Owned by the
   partition. */
const int *partition_group(const Partition *partition, int g, int *n_items);

#endif /* VECTORIZE_PARTITION_H */
