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
#include "vectorize.h"
#include "atoms/affine.h"
#include "subexpr.h"

/* A loop body is x[i], optionally wrapped in one supported unary map. */
static const index_expr *scalar_entry(const expr *term)
{
    const expr *entry = term->unary_map ? term->left : term;
    if (!expr_is_index(entry) || entry->size != 1) return NULL;
    const expr *x = entry->left;
    if (x->var_id == NOT_A_VARIABLE || (x->d1 != 1 && x->d2 != 1)) return NULL;
    return (const index_expr *) entry;
}

static bool matches(const expr *term, const expr *x, unary_constructor_fn map, int i)
{
    const index_expr *entry = scalar_entry(term);
    return entry && entry->base.left == x && term->unary_map == map &&
           entry->indices[0] == i;
}

static expr *reduce_loop(expr *root)
{
    if (!expr_is_add(root)) return root;
    const index_expr *last = scalar_entry(root->right);
    if (!last) return root;
    expr *x = last->base.left;
    unary_constructor_fn map = root->right->unary_map;
    if (x->size < VECTORIZE_MIN_GROUP) return root;

    /* A loop accumulator is left-deep: inspect the most recent term first. */
    expr *acc = root;
    for (int i = x->size - 1; i > 0; i--)
    {
        if (!expr_is_add(acc) || !matches(acc->right, x, map, i)) return root;
        acc = acc->left;
    }
    /* A loop can start with its first term or a literal zero, not a parameter
       whose current value happens to be zero. */
    if (expr_is_add(acc) && acc->left->size == 1 &&
        expr_is_fixed_parameter(acc->left) && acc->left->value[0] == 0.0)
    {
        acc = acc->right;
    }
    if (!matches(acc, x, map, 0)) return root;
    return new_sum(map ? map(x) : x, -1);
}

static expr *batch_rows(expr **rows, int n)
{
    if (n < VECTORIZE_MIN_GROUP) return NULL;
    const index_expr *first = scalar_entry(rows[0]);
    if (!first || first->base.left->size != n) return NULL;
    expr *x = first->base.left;
    unary_constructor_fn map = rows[0]->unary_map;
    for (int i = 0; i < n; i++)
    {
        if (!matches(rows[i], x, map, i)) return NULL;
    }
    return map ? map(x) : x;
}

expr *vectorize_expr(expr *root)
{
    expr *result = reduce_loop(root);
    expr_retain(result);
    return result;
}

int vectorize_exprs(expr **roots, int n_roots, int n_separate)
{
    for (int i = 0; i < n_separate; i++)
    {
        roots[i] = vectorize_expr(roots[i]);
    }
    if (n_roots == n_separate) return n_roots;
    expr *batch = batch_rows(roots + n_separate, n_roots - n_separate);
    if (batch)
    {
        expr_retain(batch);
        roots[n_separate] = batch;
        return n_separate + 1;
    }
    for (int i = n_separate; i < n_roots; i++) expr_retain(roots[i]);
    return n_roots;
}
