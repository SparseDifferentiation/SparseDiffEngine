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
#include "concat.h"
#include "atoms/affine.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "utils.h"
#include <stdint.h>
#include <string.h>

/* concat_nodes calls the rules and the rules call concat_nodes. Beyond this
   depth it builds an hstack without asking the rules. */
#define MAX_CONCAT_DEPTH 1000

/* One slot of the table. nodes is NULL in an empty slot. */
typedef struct
{
    expr **nodes; /* a copy of the k pointers; no references */
    int k;
    uint64_t hash; /* of the k pointers */
    expr *concat;  /* the slot holds one reference */
} Concat_cache_slot;

struct Concatenator
{
    Concat_cache_slot *slots; /* hash table with open addressing, keyed on the
                                 list of node pointers */
    int n;                    /* entries */
    int cap;                  /* slots: 0 or a power of two */
    int depth;                /* of the recursion in concat_nodes */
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

/* Returns the slot that holds these k nodes, or else the empty slot where they
   go. The table is never full. */
static Concat_cache_slot *find_slot(const Concatenator *c, expr **nodes, int k,
                                    uint64_t hash)
{
    uint64_t mask = (uint64_t) c->cap - 1;
    for (uint64_t i = hash & mask;; i = (i + 1) & mask)
    {
        Concat_cache_slot *slot = &c->slots[i];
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

/* Doubles the table and moves its entries to their new slots. */
static void grow_table(Concatenator *c)
{
    Concat_cache_slot *old = c->slots;
    int old_cap = c->cap;
    c->cap = old_cap > 0 ? 2 * old_cap : 64;
    c->slots = (Concat_cache_slot *) sp_calloc(c->cap, sizeof(Concat_cache_slot));
    for (int i = 0; i < old_cap; i++)
    {
        if (old[i].nodes != NULL)
        {
            *find_slot(c, old[i].nodes, old[i].k, old[i].hash) = old[i];
        }
    }
    sp_free(old);
}

/* Returns the concatenation remembered for these k nodes, or NULL. */
static expr *cache_find(const Concatenator *c, expr **nodes, int k)
{
    if (c->n == 0)
    {
        return NULL;
    }
    return find_slot(c, nodes, k, hash_nodes(nodes, k))->concat;
}

/* Remembers z for these k nodes, which are not in the table yet, and takes a
   reference to z. */
static void cache_add(Concatenator *c, expr **nodes, int k, expr *z)
{
    if (2 * (c->n + 1) > c->cap)
    {
        grow_table(c); /* keeps the table at most half full */
    }
    uint64_t hash = hash_nodes(nodes, k);
    Concat_cache_slot *slot = find_slot(c, nodes, k, hash);
    slot->nodes = (expr **) sp_malloc(k * sizeof(expr *));
    memcpy(slot->nodes, nodes, k * sizeof(expr *));
    slot->k = k;
    slot->hash = hash;
    slot->concat = z;
    expr_retain(z);
    c->n++;
}

Concatenator *new_concatenator(void)
{
    return (Concatenator *) sp_calloc(1, sizeof(Concatenator));
}

void free_concatenator(Concatenator *concatenator)
{
    for (int i = 0; i < concatenator->cap; i++)
    {
        Concat_cache_slot *slot = &concatenator->slots[i];
        if (slot->nodes != NULL)
        {
            free_expr(slot->concat);
            sp_free(slot->nodes);
        }
    }
    sp_free(concatenator->slots);
    sp_free(concatenator);
}

expr *concat_nodes(Concatenator *concatenator, expr **nodes, int k)
{
    if (k == 1)
    {
        return nodes[0];
    }
    expr *z = cache_find(concatenator, nodes, k);
    if (z != NULL)
    {
        return z;
    }
    concatenator->depth++;
    if (concatenator->depth <= MAX_CONCAT_DEPTH)
    {
        z = try_concat_nodes(concatenator, nodes, k);
    }
    concatenator->depth--;
    if (z == NULL)
    {
        z = new_hstack(nodes, k, nodes[0]->n_vars);
    }
    cache_add(concatenator, nodes, k, z);
    return z;
}
