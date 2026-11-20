# Solving Linear Systems

## Gaussian elimination

We want to solve $A\mathbf{x} = \mathbf{b}$ for a square matrix $A$. For example

$$\begin{pmatrix} 2 & 1 & -1 \\ -3 & -1 & 2 \\ -2 & 1 & 2 \end{pmatrix} \begin{pmatrix} x \\ y \\ z \end{pmatrix} = \begin{pmatrix} 8 \\ -11 \\ -3 \end{pmatrix}.$$

Elimination produces an upper triangular system, solved by back substitution:

$$x_i = \frac{1}{u_{ii}} \left( c_i - \sum_{j=i+1}^{n} u_{ij} x_j \right), \qquad i = n, n-1, \ldots, 1.$$

The cost is about $\frac{2}{3} n^3$ operations.

## Conditioning

The condition number $\kappa(A) = \|A\| \, \|A^{-1}\|$ bounds the relative error:

$$\frac{\|\mathbf{x} - \tilde{\mathbf{x}}\|}{\|\mathbf{x}\|} \le \kappa(A) \, \frac{\|\mathbf{b} - \tilde{\mathbf{b}}\|}{\|\mathbf{b}\|}.$$

| method | cost | needs |
|---|---|---|
| Gaussian elimination | $O(n^3)$ | $\det A \ne 0$ |
| Cholesky | $\frac{1}{3} n^3$ | $A = A^T$, positive definite |
| Jacobi iteration | $O(n^2)$ per step | diagonal dominance |

Things to check before choosing a method:

1. Is $A$ symmetric?
2. Is $A$ sparse?
   - If yes, prefer an iterative method.
3. How large is $\kappa(A)$?[^cond]

For the Hilbert matrix $H_{ij} = \frac{1}{i + j - 1}$ the condition number grows very fast; the residual is

$$\mathbf{r} = \mathbf{b} - A\tilde{\mathbf{x}} = \begin{pmatrix} b_1 - a_{11}\tilde{x}_1 - a_{12}\tilde{x}_2 - a_{13}\tilde{x}_3 - a_{14}\tilde{x}_4 - a_{15}\tilde{x}_5 - a_{16}\tilde{x}_6 \end{pmatrix} + \cdots + \begin{pmatrix} b_n - a_{n1}\tilde{x}_1 - a_{n2}\tilde{x}_2 - \cdots - a_{nn}\tilde{x}_n \end{pmatrix}.$$

[^cond]: A rule of thumb: about $\log_{10} \kappa(A)$ decimal digits are lost.
