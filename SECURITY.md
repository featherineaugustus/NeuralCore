# Security policy

Only the latest version on `main` receives fixes.

Please report vulnerabilities privately through the repository's **Security** tab ("Report a
vulnerability") rather than in a public issue. Include a minimal reproduction if you can.

Memory-safety problems reachable through the public API with valid object lifetimes are in scope,
such as an out-of-bounds access caused by unusual shapes. NeuralCore does not currently parse files
or accept network input.
