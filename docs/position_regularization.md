# Optional position and turnover regularization

The MSE training objective can optionally add two dimensionless quadratic
terms. For fixed per-instrument scales `a_i` (the controlled pilot uses
`[1, 25]`), holdings are `delta[k,i]` and trades are
`delta[k,i] - delta[k-1,i]`, with `delta[-1] = 0`:

\[
R_{pos}=\operatorname{mean}_{paths,k,i}(\delta_{k,i}/a_i)^2,\qquad
R_{turn}=\operatorname{mean}_{paths,k,i}((\delta_{k,i}-\delta_{k-1,i})/a_i)^2.
\]

The optimized loss is `MSE + lambda_pos * R_pos + lambda_turn * R_turn`.
`R_pos` and `R_turn` are dimensionless; each lambda has units of currency
squared so every addend has the same units as squared P&L. The scale only
normalizes instrument units. These are soft penalties: there is no clipping or
position cap. Both coefficients default to zero, preserving the original MSE
objective. They are currently supported only for MSE training.
