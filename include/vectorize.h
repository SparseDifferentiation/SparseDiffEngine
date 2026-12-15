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
 * concatenation, using that an elementwise atom commutes with
 * concatenation:
 *
 *     concat_j f(a_j, b_j) = f(concat_j a_j, concat_j b_j)
 *
 * At the leaves, entries of one array become a single gather (or the array),
 * constants one constant, and k copies of a scalar a broadcast. For example
 *
 *     cos(x[0]) + ... + cos(x[n-1])  ->  sum(cos(x))
 *
 * Full sums and multiplications by constants have rules of their own; anything
 * else is concatenated with an hstack.
 *
 * The pass has five parts, each in a file of its own in src/vectorize/:
 *
 *   graph          what the input looks like: the nodes numbered children
 *                  first, a signature for each (a hash of its atom, its shape
 *                  and its children's signatures, but of no data, so the n
 *                  terms cos(x[i]) get one signature), and the chains of adds
 *   partition      which items of a list go together, from their signatures
 *   concatenation  one node that computes the concatenation of k nodes
 *   rules          how k nodes of one kind of atom become one
 *   rewrite        finds the lists (the terms of a chain, the args of an
 *                  hstack, the roots), asks the parts above and puts the
 *                  results back into the graph
 *
 * The pass recognises an atom by its type (atom_types.h). Supporting a new kind
 * of atom means adding its rule to src/vectorize/rules.c; the univariate atoms
 * built on new_elementwise need nothing.
 *
 * The pass changes the child pointers of the nodes it keeps instead of copying
 * them, so it must run before jacobian_init / wsum_hess_init and must not be
 * given nodes of an initialized problem. It changes the order of summation, so
 * values agree to rounding only.
 */

/* Smaller groups are left alone, so that hand-vectorized code such as
   sum(x**2) + sum(y**2) is not rewritten. */
#define VECTORIZE_MIN_GROUP 8

/* Vectorizes the DAG under the roots and replaces each root by its
   equivalent. There are two lists of roots. Each root in 'separate' is
   replaced on its own (a problem's objective). The roots in 'concat' are a
   concatenation (a problem's constraints): isomorphic ones are merged,
   wherever they are in the list, and the new roots are written to the front
   of 'concat'. Their concatenation has the same rows in the same order as
   before; if a merge moves rows, 'concat' gets a single root that puts them
   back. Returns the new number of roots in 'concat'. Either list can be
   empty.

   The pass takes over the caller's references: the caller must own one
   reference for each root it passes in (two for a node passed twice), and
   owns one for each root returned. A root the pass replaced or merged away
   is released, so the caller must not use the old pointers afterwards.

   If 'n_merged' is not NULL, it gets the number of items the pass merged: the
   terms of sums, args of hstacks and roots in 'concat' that became part of a
   merged expression. It is 0 if the pass changed nothing. */
int vectorize_exprs(expr **separate, int n_separate, expr **concat, int n_concat,
                    int *n_merged);

/* One root:  root = vectorize_expr(root); */
expr *vectorize_expr(expr *root);

#endif /* VECTORIZE_H */
