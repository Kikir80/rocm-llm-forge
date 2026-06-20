# Contributing to ROCm-LLM-Forge

Thank you for your interest in contributing! Here's how to get started.

## Development Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/rocm-llm-forge.git
cd rocm-llm-forge

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/
```

## Code Style

- We use **Black** for formatting and **Ruff** for linting
- Run before committing:
  ```bash
  black src/ tests/ benchmarks/
  ruff check src/ tests/ benchmarks/
  ```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests if applicable
5. Run the test suite (`pytest`)
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## Reporting Issues

- Use GitHub Issues
- Include ROCm version, GPU model, and Python version
- Provide a minimal reproduction if possible

## Areas for Contribution

- 🔧 **Kernel Optimization**: HIP kernels for attention, GEMM
- 📊 **Benchmarks**: Performance testing across GPU models
- 📖 **Documentation**: Examples, tutorials, architecture docs
- 🐛 **Bug Fixes**: Issues with specific models or configurations
- 🧪 **Testing**: Unit tests, integration tests
- 🌐 **API Features**: Streaming, function calling, tool use

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
