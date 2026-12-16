# JobPilot

Local-first AI job-matching and application tracking agent powered by [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) and [Ollama](https://ollama.com).

## Phase 0 Quick Setup (Windows 11)

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
uv run python .\scripts\smoke_test.py
```

## Known Issues

- **OpenJarvis rate-limiter warning:** On Windows wheels installed from PyPI (`OpenJarvis>=1.0.4`), OpenJarvis may log `Failed to set up rate limiter: No module named 'openjarvis_rust'`. This is harmless and inference continues normally without the optional Rust extension.

*(Full architecture diagram, benchmarks, and documentation will be completed in Phase 6.)*
