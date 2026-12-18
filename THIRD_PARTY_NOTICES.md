# Third-Party Notices

ClarabelCpp includes ported algorithms and vendored single-header test/benchmark
dependencies subject to their respective open-source licenses.

## 1. AMD Ordering (`src/qdldl/amd.hpp`, `src/qdldl/amd.cpp`)

Ported from the Rust `amd` crate (v0.2.2), itself a port of SuiteSparse AMD,
under the 3-Clause BSD License:

```text
AMD, Copyright (c), 1996-2015, Timothy A. Davis,
Patrick R. Amestoy, and Iain S. Duff.
Copyright (c) 2011-2022 Richard W. Lincoln.
All Rights Reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the organizations to which the authors are
      affiliated, nor the names of its contributors may be used to endorse
      or promote products derived from this software without specific prior
      written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## 2. Clarabel Algorithmic Reference (`Apache-2.0`)

The solver formulation, equilibration, cone algebra, and QDLDL integration are
ported from Clarabel.rs (Copyright 2022 University of Oxford Control Group,
Apache License 2.0). See [LICENSE](LICENSE).

## 3. Vendored Single-Header Test & Benchmark Libraries (`MIT`)

- `third_party/doctest/doctest.h`: doctest — Copyright (c) 2016-2023 Viktor
  Kirilov, MIT License (full license text embedded in header).
- `third_party/nanobench/nanobench.h`: nanobench — Copyright (c) 2019-2025
  Martin Leitner-Ankerl, MIT License (full license text embedded in header).
