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

/* What the two halves of the vectorization pass share (see include/vectorize.h
   for the design): pass.c decides which nodes to merge and builds their
   concatenation, rules.c holds the rules that merge k nodes of one atom into
   one. */

#include "atoms/affine.h"
#include "expr.h"
#include "subexpr.h"
#include <stdbool.h>

/* the state of a pass; only pass.c looks inside */
typedef struct Pass Pass;

/* One node whose flat value is the concatenation of k nodes of equal shape;
   only the flat (column-major) layout of the result is defined. Each
   concatenation is built once and remembered, so asking again returns the
   same node. Falls back to an hstack of the nodes when no rule applies.
   (pass.c) */
expr *vec_concat(Pass *p, expr **nodes, int k);

/* concatenate by one of the rules, or NULL when no rule does better than an
   hstack of the nodes (rules.c) */
expr *vec_try_concat(Pass *p, expr **nodes, int k);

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

#endif /* VECTORIZE_INTERNAL_H */
