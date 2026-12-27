# Pre-run DP protocol amendment

Declared before any DP matrix observation: compare the baseline implicit default (10) directly against an isolated candidate implicit default (11), rather than first repeating the same matrix with an explicit11 setting and then repeating both arms again. The predeclared pool, reduction-based selection, two alternating repeats, source checksums, 30-second outer wall limit, 4 GiB RSS guard and original-tree validation are unchanged. Both arms remove the terminal-count environment override.

The candidate changes only the fallback default in `dw_max_terminals`, with matching documentation and tests. Valid explicit overrides and the existing label memory guard remain unchanged. Retain the candidate only if the local measurements support it. The prior-known T3/001 explicit11 diagnostic remains preliminary and is labelled separately from the twelve newly screened11-terminal cases.
