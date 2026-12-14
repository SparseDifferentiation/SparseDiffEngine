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
#include "partition.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "vectorize.h"
#include <stdbool.h>
#include <stdlib.h>

struct Partition
{
    int *items; /* the items of all groups, one group after the other */
    int *start; /* group g is items[start[g]], ..., items[start[g + 1] - 1] */
    int n_groups;
};

/* An item of a list that may be reordered. */
typedef struct
{
    uint64_t key, subkey;
    int pos;   /* its place in the list */
    int group; /* the smallest item of its group, LEFT_OVER until it has one */
} Item;

#define LEFT_OVER (-1)

/* Returns the partition whose groups are the runs of equal labels: items[i] is
   in the group label[i]. Takes over items. */
static Partition *new_partition_from_labels(int *items, const int *label, int n)
{
    Partition *partition = (Partition *) sp_malloc(sizeof(Partition));
    partition->items = items;
    partition->start = (int *) sp_malloc((n + 1) * sizeof(int));
    partition->n_groups = 0;
    for (int i = 0; i < n; i++)
    {
        if (i == 0 || label[i] != label[i - 1])
        {
            partition->start[partition->n_groups++] = i;
        }
    }
    partition->start[partition->n_groups] = n;
    return partition;
}

Partition *new_partition_fixed_order(const uint64_t *key, int n)
{
    int *items = (int *) sp_malloc(n * sizeof(int));
    int *label = (int *) sp_malloc(n * sizeof(int));
    for (int start = 0, end; start < n; start = end)
    {
        /* [start, end): the neighbours with the key of start */
        end = start + 1;
        while (end < n && key[end] == key[start])
        {
            end++;
        }
        bool is_group = end - start >= VECTORIZE_MIN_GROUP;
        for (int i = start; i < end; i++)
        {
            items[i] = i;
            label[i] = is_group ? start : i;
        }
    }
    Partition *partition = new_partition_from_labels(items, label, n);
    sp_free(label);
    return partition;
}

static int by_key_subkey_pos(const void *pa, const void *pb)
{
    const Item *a = (const Item *) pa;
    const Item *b = (const Item *) pb;
    if (a->key != b->key)
    {
        return a->key < b->key ? -1 : 1;
    }
    if (a->subkey != b->subkey)
    {
        return a->subkey < b->subkey ? -1 : 1;
    }
    return a->pos - b->pos;
}

static int by_group_subkey_pos(const void *pa, const void *pb)
{
    const Item *a = (const Item *) pa;
    const Item *b = (const Item *) pb;
    if (a->group != b->group)
    {
        return a->group - b->group;
    }
    if (a->subkey != b->subkey)
    {
        return a->subkey < b->subkey ? -1 : 1;
    }
    return a->pos - b->pos;
}

/* Returns the end of the run that starts at start: the items with its key and,
   with same_subkey, its subkey too. The items are sorted by key, then subkey. */
static int run_end(const Item *items, int start, int n, bool same_subkey)
{
    int end = start + 1;
    while (end < n && items[end].key == items[start].key &&
           (!same_subkey || items[end].subkey == items[start].subkey))
    {
        end++;
    }
    return end;
}

/* Sets the group of every item. The items are sorted by key, then subkey, then
   position, so the first item of a run is its smallest. */
static void assign_groups(Item *items, int n)
{
    /* step 1: enough items with the same key and subkey */
    for (int start = 0, end; start < n; start = end)
    {
        end = run_end(items, start, n, true);
        bool is_group = end - start >= VECTORIZE_MIN_GROUP;
        for (int i = start; i < end; i++)
        {
            items[i].group = is_group ? items[start].pos : LEFT_OVER;
        }
    }

    /* steps 2 and 3: the items left of one key are pooled if there are enough
       of them, and are groups of their own otherwise */
    for (int start = 0, end; start < n; start = end)
    {
        end = run_end(items, start, n, false);
        int n_left = 0, smallest = n;
        for (int i = start; i < end; i++)
        {
            if (items[i].group == LEFT_OVER)
            {
                n_left++;
                smallest = items[i].pos < smallest ? items[i].pos : smallest;
            }
        }
        bool is_pool = n_left >= VECTORIZE_MIN_GROUP;
        for (int i = start; i < end; i++)
        {
            if (items[i].group == LEFT_OVER)
            {
                items[i].group = is_pool ? smallest : items[i].pos;
            }
        }
    }
}

Partition *new_partition_free_order(const uint64_t *key, const uint64_t *subkey,
                                    int n)
{
    if (n == 0)
    {
        return new_partition_from_labels(NULL, NULL, 0);
    }

    Item *sorted = (Item *) sp_malloc(n * sizeof(Item));
    for (int i = 0; i < n; i++)
    {
        sorted[i].key = key[i];
        sorted[i].subkey = subkey[i];
        sorted[i].pos = i;
    }
    qsort(sorted, n, sizeof(Item), by_key_subkey_pos);
    assign_groups(sorted, n);

    /* Groups by their smallest item. Inside a group of step 1 the subkeys are
       equal, so its items are in increasing order. */
    qsort(sorted, n, sizeof(Item), by_group_subkey_pos);

    int *items = (int *) sp_malloc(n * sizeof(int));
    int *label = (int *) sp_malloc(n * sizeof(int));
    for (int i = 0; i < n; i++)
    {
        items[i] = sorted[i].pos;
        label[i] = sorted[i].group;
    }
    Partition *partition = new_partition_from_labels(items, label, n);
    sp_free(label);
    sp_free(sorted);
    return partition;
}

void free_partition(Partition *partition)
{
    if (partition == NULL)
    {
        return;
    }
    sp_free(partition->items);
    sp_free(partition->start);
    sp_free(partition);
}

int partition_n_groups(const Partition *partition)
{
    return partition->n_groups;
}

const int *partition_group(const Partition *partition, int g, int *n_items)
{
    *n_items = partition->start[g + 1] - partition->start[g];
    return partition->items + partition->start[g];
}
