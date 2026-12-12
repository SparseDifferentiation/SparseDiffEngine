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
#include "subexpr.h"
#include "vectorize.h"
#include "vectorize_internal.h"
#include <stdlib.h>

/* vec_concat: what is the same for every kind of node. Look up a concatenation built
   before, try the rules (rules.c), fall back to an hstack, and remember the
   result. */

/* vec_concat recurses down the terms; below this depth it hstacks what is left */
#define MAX_CONCAT_DEPTH 1000

/* The concatenation of these k nodes, if it was built before. They are remembered
   in a list under their first node. */
static expr *find_concat(Pass *p, expr **nodes, int k)
{
    if (nodes[0]->pass_id == 0)
    {
        return NULL; /* a node the pass created, not yet in a concatenation */
    }
    int entry = p->info[nodes[0]->pass_id].first_memo;
    while (entry > 0)
    {
        Concat_memo *memo = &p->memo[entry - 1];
        if (memo->k == k && memcmp(memo->nodes, nodes, k * sizeof(expr *)) == 0)
        {
            return memo->concat;
        }
        entry = memo->next;
    }
    return NULL;
}

/* Remember z as the concatenation of these k nodes; the pass holds a reference to it
 */
static void remember_concat(Pass *p, expr **nodes, int k, expr *z)
{
    if (nodes[0]->pass_id == 0)
    {
        add_info(p, nodes[0]);
    }
    Node_info *first = &p->info[nodes[0]->pass_id];
    Concat_memo memo = {(expr **) sp_malloc(k * sizeof(expr *)), k, z,
                        first->first_memo};
    memcpy(memo.nodes, nodes, k * sizeof(expr *));
    expr_retain(z);
    PUSH(p->memo, p->n_memo, p->cap_memo, memo);
    first->first_memo = p->n_memo;
}

/* Each concatenation is built once, so shared subexpressions stay shared and the
   work follows the DAG, not its expansion */
expr *vec_concat(Pass *p, expr **nodes, int k)
{
    if (k == 1)
    {
        return nodes[0];
    }
    expr *z = find_concat(p, nodes, k);
    if (z != NULL)
    {
        return z;
    }
    p->depth++;
    if (p->depth <= MAX_CONCAT_DEPTH)
    {
        z = vec_try_concat(p, nodes, k);
    }
    p->depth--;
    if (z == NULL)
    {
        z = new_hstack(nodes, k, nodes[0]->n_vars);
    }
    remember_concat(p, nodes, k, z);
    return z;
}
