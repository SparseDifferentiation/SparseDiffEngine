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
#include "sparsediff_linalg/tracked_alloc.h"
#include "vectorize_internal.h"
#include <stdint.h>
#include <string.h>

/* The table of the concatenations built so far: a hash table with open
   addressing, keyed on the list of nodes that were concatenated (their
   addresses, in order). It knows nothing about the nodes and holds no
   reference to them. */

/* One slot of the table; nodes is NULL in an empty slot */
struct Concat_cache_slot
{
    expr **nodes; /* a copy of the k nodes */
    int k;
    uint64_t hash; /* of the k nodes */
    expr *concat;
};

static uint64_t hash_nodes(expr **nodes, int k)
{
    uint64_t h = (uint64_t) k;
    for (int j = 0; j < k; j++)
    {
        h = hash_combine(h, (uint64_t) (uintptr_t) nodes[j]);
    }
    return h;
}

/* The slot of these k nodes: the one that holds them, or else the empty one
   where they go. The table is never full. */
static Concat_cache_slot *find_slot(const Concat_cache *cache, expr **nodes, int k,
                                    uint64_t hash)
{
    uint64_t mask = (uint64_t) cache->cap - 1;
    for (uint64_t i = hash & mask;; i = (i + 1) & mask)
    {
        Concat_cache_slot *slot = &cache->slots[i];
        if (slot->nodes == NULL)
        {
            return slot;
        }
        if (slot->hash == hash && slot->k == k &&
            memcmp(slot->nodes, nodes, k * sizeof(expr *)) == 0)
        {
            return slot;
        }
    }
}

/* double the table and move its entries to their new slots */
static void grow_table(Concat_cache *cache)
{
    Concat_cache_slot *old = cache->slots;
    int old_cap = cache->cap;
    cache->cap = old_cap > 0 ? 2 * old_cap : 64;
    cache->slots =
        (Concat_cache_slot *) sp_calloc(cache->cap, sizeof(Concat_cache_slot));
    for (int i = 0; i < old_cap; i++)
    {
        if (old[i].nodes != NULL)
        {
            *find_slot(cache, old[i].nodes, old[i].k, old[i].hash) = old[i];
        }
    }
    sp_free(old);
}

expr *concat_cache_find(const Concat_cache *cache, expr **nodes, int k)
{
    if (cache->n == 0)
    {
        return NULL;
    }
    return find_slot(cache, nodes, k, hash_nodes(nodes, k))->concat;
}

void concat_cache_add(Concat_cache *cache, expr **nodes, int k, expr *z)
{
    if (2 * (cache->n + 1) > cache->cap)
    {
        grow_table(cache); /* keeps the table at most half full */
    }
    uint64_t hash = hash_nodes(nodes, k);
    Concat_cache_slot *slot = find_slot(cache, nodes, k, hash);
    slot->nodes = (expr **) sp_malloc(k * sizeof(expr *));
    memcpy(slot->nodes, nodes, k * sizeof(expr *));
    slot->k = k;
    slot->hash = hash;
    slot->concat = z;
    cache->n++;
}

void free_concat_cache(Concat_cache *cache)
{
    for (int i = 0; i < cache->cap; i++)
    {
        sp_free(cache->slots[i].nodes);
    }
    sp_free(cache->slots);
}
