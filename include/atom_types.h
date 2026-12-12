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
#ifndef ATOM_TYPES_H
#define ATOM_TYPES_H

/* Which atom a node is. Set by the atom's constructor; ATOM_UNKNOWN must be 0
   (nodes are calloc'ed). Constructors that differ only in an attribute share
   a type (e.g. new_sum for every axis). */
typedef enum
{
    ATOM_UNKNOWN = 0,
    /* affine */
    ATOM_ADD,
    ATOM_BROADCAST,
    ATOM_CONVOLVE,
    ATOM_DIAG_VEC,
    ATOM_HSTACK,
    ATOM_INDEX,
    ATOM_KRON,
    ATOM_LEFT_MATMUL,
    ATOM_NEG,
    ATOM_PARAMETER,
    ATOM_PROMOTE,
    ATOM_RESHAPE,
    ATOM_SCALAR_MULT,
    ATOM_SUM,
    ATOM_TRACE,
    ATOM_TRANSPOSE,
    ATOM_VARIABLE,
    ATOM_VECTOR_MULT,
    /* elementwise */
    ATOM_ASINH,
    ATOM_ATAN,
    ATOM_ATANH,
    ATOM_COS,
    ATOM_ENTR,
    ATOM_EXP,
    ATOM_LOG,
    ATOM_LOGISTIC,
    ATOM_NORMAL_CDF,
    ATOM_POWER,
    ATOM_SIN,
    ATOM_SINH,
    ATOM_TAN,
    ATOM_TANH,
    ATOM_XEXP,
    /* bivariate */
    ATOM_ATAN2,
    ATOM_MATMUL,
    ATOM_MULTIPLY,
    ATOM_QUAD_OVER_LIN,
    ATOM_REL_ENTR,
    /* other */
    ATOM_PROD,
    ATOM_PROD_AXIS_ONE,
    ATOM_PROD_AXIS_ZERO,
    ATOM_QUAD_FORM
} atom_type;

#endif /* ATOM_TYPES_H */
