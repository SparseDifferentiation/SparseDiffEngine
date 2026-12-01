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
#ifndef VECTORIZE_H
#define VECTORIZE_H

#include "expr.h"

/* Re-vectorization of scalar-unrolled expression DAGs.
 *
 * A user loop produces a left-deep chain of binary adds over per-entry nodes,
 * e.g. cos(x[0]) + cos(x[1]) + ... + cos(x[n-1]). This pass recovers the
 * compact form sum(cos(x)): each add chain is flattened, its operands are
 * bucketed by structural skeleton (op identity and shape, recursively; data
 * such as indices and constant values excluded), and every bucket of
 * isomorphic operands is replaced by one vectorized node built through the
 * atoms' `stack` hooks, then summed. Whatever cannot be stacked falls back to an
 * explicit hstack, which is always correct. hstack nodes whose args are
 * isomorphic are collapsed the same way.
 *
 * Ownership follows the constructor convention: the returned node is floating
 * (refcount 0) when it is fresh, or it is `root` itself when nothing changed.
 * The caller keeps ownership of `root`:
 *
 *     expr *v = vectorize_expr(root);
 *     if (v != root) free_expr(root);
 *
 * Shared nodes below the roots are rewired in place (a child is only ever
 * replaced by a node with the same value and shape). The pass must run before
 * any jacobian_init / wsum_hess_init on any tree sharing nodes with the roots.
 * The summation order inside a chain changes, so values agree only to rounding.
 */
expr *vectorize_expr(expr *root);

/* Smallest group of isomorphic operands (of an add chain) or args (of an
   hstack) that is stacked. Stacking saves per-node overhead and the growing
   partial sums of a long chain, both of which scale with the group size, at a
   roughly fixed cost (a stack copy, pass-through nodes, and sometimes a slower
   kernel than the atom has for its unstacked children). A few like terms, as in
   hand-vectorized code such as sx**2 + sy**2, are therefore left alone; loops
   produce groups far above the threshold. */
#define VECTORIZE_MIN_GROUP_DEFAULT 8
extern int vectorize_min_group;

/* Same, for several roots sharing one memo: shared subtrees are rewritten
   once and stay shared. out[i] is the replacement of roots[i] (floating when
   fresh, roots[i] itself when unchanged). */
void vectorize_exprs(expr **roots, int n_roots, expr **out);

/* ------------------------------------------------------------------------
   Helpers for the atoms' `stack` hooks
   ------------------------------------------------------------------------ */

/* Concatenation of k nodes of equal shape along the flat column-major layout:
   zips through stackable atoms, otherwise builds an hstack. Only the flat
   layout is guaranteed; the shape is (d1, k*d2) unless the result is an
   existing node (a collapsed index returns the bare variable). Never NULL. */
expr *vectorize_zip(expr **nodes, int k);

/* vectorize_zip over nodes[j]->left (right == false) or nodes[j]->right. */
expr *vectorize_zip_children(expr **nodes, int k, bool right);

/* Give two equal-size zipped operands the same shape for a constructor that
   asserts it, reshaping the one that is not a bare variable. */
void vectorize_align(expr **a, expr **b);

#endif /* VECTORIZE_H */
