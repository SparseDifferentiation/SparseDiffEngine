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
#ifndef VECTORIZE_INTERNAL_H
#define VECTORIZE_INTERNAL_H

/* Shared by the two halves of the vectorization pass (see include/vectorize.h
   for the design): concat.c and rules.c merge k nodes into one, pass.c decides
   which nodes to merge. */

#include "atoms/affine.h"
#include "expr.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* ------------------------------------------------------------------------
   The pass state: info[node->pass_id] for every node under the roots,
   numbered children first. The pass holds a reference to these nodes, to
   their replacements and to every concatenation, so nothing is freed while it runs.
   ------------------------------------------------------------------------ */
typedef struct
{
    expr *node;
    expr *replacement; /* the node's replacement (itself until it is rewritten) */
    uint64_t sig;      /* structure of the subtree: equal for isomorphic nodes */
    uint64_t sources;  /* the nodes that the subtree's index nodes read from */
    int n_parents;     /* references from other nodes' children, and from roots */
    int first_memo; /* 1 + index of the last concatenation built with this node first
                     */
    bool in_parent_chain; /* an add that is part of its only parent's chain */
} Node_info;

typedef struct
{
    expr **nodes; /* a copy of the k nodes */
    int k;
    expr *concat;
    int next; /* 1 + index of the next concatenation with the same first node */
} Concat_memo;

typedef struct
{
    Node_info *info; /* 1-based: the nodes under the roots, then nodes of the pass */
    int n_info, cap_info;
    Concat_memo *memo;
    int n_memo, cap_memo;
    int depth; /* of the recursion in vec_concat */
} Pass;

/* room for element n of the array v */
static inline void *grow(void *v, int n, int *cap, size_t size)
{
    if (n < *cap)
    {
        return v;
    }
    *cap = 2 * n + 64;
    return sp_realloc(v, *cap * size);
}
#define PUSH(v, n, cap, x) ((v) = grow(v, n, &(cap), sizeof *(v)), (v)[(n)++] = (x))

/* give node the next number and a fresh Node_info */
static inline Node_info *add_info(Pass *p, expr *node)
{
    p->info =
        (Node_info *) grow(p->info, p->n_info + 1, &p->cap_info, sizeof(Node_info));
    node->pass_id = ++p->n_info;
    Node_info *info = &p->info[p->n_info];
    memset(info, 0, sizeof(Node_info));
    info->node = info->replacement = node;
    return info;
}

/* a constant leaf: a parameter that is not updatable */
static inline bool is_constant(const expr *node)
{
    return node->type == ATOM_PARAMETER &&
           ((const parameter_expr *) node)->param_id == PARAM_FIXED;
}

/* z, as a node of shape (d1, d2) */
static inline expr *as_shape(expr *z, int d1, int d2)
{
    return z->d1 == d1 && z->d2 == d2 ? z : new_reshape(z, d1, d2);
}

/* ------------------------------------------------------------------------
   Concatenation (concat.c): one node whose flat value is the concatenation of k
   nodes of equal shape. Only the flat (column-major) layout of the result is
   defined.
   ------------------------------------------------------------------------ */

/* Each concatenation is built once and remembered, so asking again returns the same
   node. Falls back to an hstack of the nodes when no rule applies. */
expr *vec_concat(Pass *p, expr **nodes, int k);

/* concatenate by one of the rules (rules.c), or NULL when no rule does better than
   an hstack of the nodes */
expr *vec_try_concat(Pass *p, expr **nodes, int k);

#endif /* VECTORIZE_INTERNAL_H */
