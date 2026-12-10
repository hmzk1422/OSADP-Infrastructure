# SODOM — Systematic Optimization and Diagnostic of Market Strategies

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-1.80%2B-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)

Hybrid Python/Rust research and trading platform. On Windows, start Docker
Desktop for UETS commands that need Linux Unix-domain sockets; market data is
bind-mounted and remains on the host. Run the Python commands from an activated
repository virtual environment with `python -m pip install -r requirements.txt`.  
SODOM is a full-fledged infrastructure built to stress-test trading ideas for limitations and compile them into executables for live execution.

# Technical Documentation
Start Here
- [Downloading SODOM (Binary/Source)](./docs/guide/getting_started.md) — How to download SODOM as a Docker container or compiled binary for AWS VPS deployment.
- [Rules & Semantics](./docs/guide/rules.md) — Coding rules and conventions used to maintain the codebase.

Engineering Documentation
- [System Architecture & Specifics 1](./docs/system/design_1.md) — Python/Rust hybrid architecture, hot-path/cold-path separation.
- [System Architecture & Specifics 2](./docs/system/design_2.md) — `uets-tools` library detailing strategy-live parity (cold strategy == hot strategy implementation?), modes (playback, live-test, test-net, live-trade), and more.
- [System Architecture & Specifics 3](./docs/system/design_3.md) — Utilizing POSIX-based integration, UDS, and related mechanisms for performance improvements.
- [Engineering Results](./docs/system/result.md) — Measured performance improvements, resource utilization, and implementation results.
- [Engineering Journal](./docs/system/journal.md) — Operational notes from running SODOM on an AWS server.

Strategy Documentation
- [Orderflow Mean Reversion (OFMR)](./docs/strategy/ofmr.md) — Utilizing triple barrier, tree models, and investigating orderflow behavior correlated with short-term price movement.
- [Out of Distribution Detection (OOD)](./docs/strategy/ood.md) — Experimental study comparing TS2Vec, TCN, VQ-VAE, and other autoencoders for market regime identification and anomalous behavior detection (Null regime) to improve strategy survivability.
- [Trading Journal](./docs/strategy/engineering_journal.md) — Notes and observations from running strategies.