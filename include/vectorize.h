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

/* Re-vectorization of expressions built by loops.
 *
 * A loop in the user's code leaves many small isomorphic expressions (the same
 * atoms in the same arrangement, differing only in indices and constants): the
 * terms of a chain of adds, the args of an hstack, or a list of constraints.
 * The pass replaces k of them by one expression that computes their
 * concatenation ("zip"), using that an elementwise atom commutes with
 * concatenation:
 *
 *     zip_j f(a_j, b_j) = f(zip_j a_j, zip_j b_j)
 *
 * At the leaves, entries of one array become a single gather (or the array),
 * constants one constant, and k copies of a scalar a broadcast. For example
 *
 *     cos(x[0]) + ... + cos(x[n-1])  ->  sum(cos(x))
 *
 * Full sums and multiplications by constants have laws of their own; anything
 * else is concatenated with an hstack.
 *
 * An elementwise atom sets `new_same_atom` in its constructor (expr.h), and
 * `same_attrs` if it has attributes; atoms built on new_elementwise inherit
 * `new_same_atom`. Other atoms need nothing.
 *
 * The pass must run before jacobian_init / wsum_hess_init. It changes the
 * order of summation, so values agree to rounding only.
 */

/* Smaller groups are left alone, so that hand-vectorized code such as
   sum(x**2) + sum(y**2) is not rewritten. */
#define VECTORIZE_MIN_GROUP 8

/* Vectorizes the DAG under roots and replaces each root by its equivalent.
   The roots after the first n_separate are a concatenation (a problem's
   constraints): runs of isomorphic ones are merged. Returns the new number
   of roots.

   The caller must hold a reference to each root it passes in, and keeps it.
   Each root returned carries a new reference that belongs to the caller. */
int vectorize_exprs(expr **roots, int n_roots, int n_separate);

/* One root:  expr *v = vectorize_expr(root);  free_expr(root); */
expr *vectorize_expr(expr *root);

#endif /* VECTORIZE_H */
