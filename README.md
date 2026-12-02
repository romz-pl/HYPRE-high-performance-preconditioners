# HYPRE: A Library of High-Performance Preconditioners

[HYPRE](https://computing.llnl.gov/projects/hypre-scalable-linear-solvers-multigrid-methods) (pronounced "hyper") is an open-source C library of scalable linear solvers and preconditioners for large sparse systems, developed at Lawrence Livermore National Laboratory's Center for Applied Scientific Computing (CASC). The name stands for High Performance Preconditioners. It is designed for distributed-memory parallel machines and has been ported to GPUs, so it runs on everything from a workstation to exascale-class systems. Its strength is in multigrid methods, especially algebraic multigrid (AMG), which is the best-known part of the library.

[HYPRE on GitHub](https://github.com/hypre-space/hypre)

## Purpose and Design Philosophy

Many scientific codes spend most of their time solving linear systems $Ax = b$ arising from discretized partial differential equations. For large problems, direct factorization becomes too expensive in memory and time, so iterative Krylov methods such as conjugate gradients (CG) or GMRES are used. These converge quickly only when paired with a good preconditioner $M \approx A$, which transforms the system into one that is easier to solve. HYPRE provides preconditioners of this kind, along with a set of Krylov solvers that can use them, and it is most often used as the preconditioner inside a Krylov method rather than as a standalone solver.

The library's central goal is scalability: the time to solve a problem should stay roughly constant as the problem size and the number of processors grow together. Multigrid methods are the main tool for achieving this. The library is organized so that a user can pick from several levels of abstraction, depending on how much structure the problem has and how much control the user wants.

## Interfaces

HYPRE offers several user interfaces, each suited to a different kind of problem.

The **IJ interface** is the most general. It lets the user assemble a matrix row by row with arbitrary global indices, without requiring the application to know how the library stores data internally. Most unstructured-grid applications use this interface.

The **Struct interface** is for problems on logically rectangular structured grids with a fixed stencil. Because the structure is known, the library can exploit it for faster and less memory-hungry operations.

The **SStruct interface** sits between the two. It handles structured grids made of several logically rectangular parts, such as multiblock domains, and can mix structured and unstructured components.

The **ParCSR** format is the underlying parallel matrix representation used by most solvers. Each MPI process owns a contiguous block of rows and stores them in a split form: a "diag" block with the columns it owns and an "offd" block with columns owned by other processes. This split lets local matrix-vector products overlap with communication.

## Major Solvers and Preconditioners

### BoomerAMG

BoomerAMG is HYPRE's flagship algebraic multigrid solver. Algebraic multigrid builds a hierarchy of coarser problems directly from the matrix entries, without needing a geometric mesh. Each level involves four steps. First, a strength-of-connection criterion, controlled by a threshold $\theta$, decides which couplings matter. Second, a coarsening algorithm chooses a subset of unknowns to keep on the coarser grid. Third, an interpolation operator $P$ transfers corrections from coarse to fine grids. Finally, the coarse-grid operator is formed with the Galerkin product $A_c = R A P$, where $R$ is usually $P^T$.

A two-grid cycle then corrects an approximate solution $x$ by smoothing, computing the residual $r = b - Ax$, solving on the coarse grid, interpolating the correction back, and smoothing again:

$$
x \leftarrow x + P\, A_c^{-1} R\,(b - Ax)
$$

Applying this recursively over the hierarchy gives the V-cycle, and the work per cycle is proportional to the number of unknowns, which is what makes multigrid optimal in principle.

BoomerAMG exposes a large number of tuning options. Coarsening choices include classical Ruge-Stüben, PMIS and HMIS, which are better suited to parallel execution, and aggressive coarsening, which reduces operator complexity at some cost to convergence. Interpolation choices include direct, classical modified, and extended+i, which handle harder problems. Smoothers include weighted Jacobi, hybrid Gauss-Seidel, $\ell_1$-Jacobi, and Chebyshev and polynomial smoothers. Users can also tune the number of levels, the maximum coarse-grid size, truncation of interpolation, and the complexity of the operators. BoomerAMG supports systems of PDEs through a "unknown approach" that treats each variable type separately. For nonsymmetric problems, the approximate ideal restriction (AIR) variant is available.

### Structured Multigrid

For structured grids, HYPRE provides PFMG, a semicoarsening-capable multigrid, and SMG, a more robust solver for anisotropic problems. Both use the Struct interface and are typically faster than AMG on problems where the geometry is regular.

### Sparse Approximate Inverses and Incomplete Factorizations

ParaSails computes a sparse approximate inverse $M \approx A^{-1}$ by solving least-squares problems on a chosen sparsity pattern. Because applying $M$ is a matrix-vector product, it parallelizes well, and it is a good choice when a smoother-based method struggles. HYPRE also provides parallel incomplete LU factorizations, including Euclid, which uses ILU(k) with parallel setup, and ILU variants such as block-Jacobi ILU. Pilut is a threshold-based parallel ILU. These are useful in problems that AMG does not handle well, such as some nonsymmetric or highly indefinite systems, though they generally scale less well than multigrid.

### Krylov Solvers

The Krylov solvers include PCG for symmetric positive-definite problems, GMRES and FlexGMRES for general nonsymmetric problems (FlexGMRES allows a variable preconditioner), and BiCGSTAB. LOBPCG is provided for computing extremal eigenvalues and eigenvectors with preconditioning.

### Auxiliary-Space Solvers for Vector-Valued Problems

HYPRE includes specialized solvers for finite element problems in $H(\text{curl})$ and $H(\text{div})$ spaces, which arise in electromagnetics and in mixed formulations of flow problems. The Auxiliary-space Maxwell Solver (AMS) and the Auxiliary-space Divergence Solver (ADS) reduce these problems to scalar Laplacian-type problems on auxiliary spaces, where AMG is effective. These solvers are important for codes that discretize Maxwell's equations, and they are used by the MFEM finite element library.

## GPU and Exascale Support

A large part of HYPRE's recent development has focused on running on GPUs. The library includes a memory and execution abstraction layer that supports CUDA, HIP (for AMD GPUs), and, more experimentally, SYCL. Matrix setup and solve operations for the main AMG and Krylov paths have been moved to the device, and the library can use unified or device memory. Coverage varies by solver, so users should check which options are supported on their target hardware before committing to a configuration. This work was carried out in part under the U.S. Exascale Computing Project.

## Building and Using HYPRE

HYPRE is built with CMake or the older autotools build. Common configuration options enable MPI, OpenMP threading, and GPU backends. A typical workflow is:

1. Build the library with MPI and the desired GPU backend enabled.
2. Create an IJ matrix and vector, set their sizes and partitioning, and insert entries.
3. Create a solver object, such as a BoomerAMG preconditioner, and optionally a Krylov solver that uses it.
4. Call the setup routine once for the matrix, then call the solve routine for each right-hand side.
5. Query the solver for iteration counts and residual norms.

The setup and solve phases are separate on purpose. In time-dependent or nonlinear simulations, the same hierarchy can often be reused across many solves, and reusing it amortizes the cost of building it. The library's distribution includes example drivers and a test driver that can be run from the command line with many options, which is a convenient way to experiment before writing application code.

Because HYPRE is a C library with a stable C API, it is commonly called from C, C++, and Fortran. Many higher-level libraries wrap it. PETSc, for instance, provides access to several HYPRE preconditioners through its own interface, and MFEM uses HYPRE as its parallel linear algebra backend. Many other scientific codes access HYPRE indirectly through these frameworks.

## Strengths and Limitations

HYPRE's main strengths are its multigrid methods, which scale well to very large problems, its broad range of parallel preconditioners, and its active GPU development. The library is permissively licensed and widely used, which means it is well tested on many architectures.

It also has limitations. It is not a general sparse direct solver, so problems where direct methods are preferable, such as small or very ill-conditioned systems, may be better handled by other packages. AMG performance depends heavily on the problem and on tuning, and default settings are not always optimal, so a user may need to experiment with coarsening, interpolation, and smoothing options. Not every solver is available on every GPU backend, and the feature set changes between releases, so the current documentation and release notes should be consulted for the version in use. Finally, the interfaces, while powerful, have a learning curve, especially for users who need the lower-level IJ and ParCSR routines.

## Summary

HYPRE is a mature, widely used library for solving large sparse linear systems on parallel computers. Its core is a family of scalable preconditioners, led by the BoomerAMG algebraic multigrid solver, supported by structured multigrid, sparse approximate inverses, incomplete factorizations, and auxiliary-space solvers for electromagnetic and mixed finite element problems. It is designed for both CPU and GPU platforms, and it is most often used as the preconditioner inside Krylov iterations in larger simulation codes. For anyone building a large-scale simulation, HYPRE is one of the first libraries to consider, though the best choice of solver and settings should be determined by testing on the specific problem and hardware.
