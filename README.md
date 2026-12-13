# mini-vllm

用 C++17 和 CPU 实现的教学型 LLM 推理引擎，借鉴 vLLM 的调度与 KV Cache 思想。
不是 vLLM 的移植，也不兼容真实模型或用于生产。详细设计和逐步实现见
[架构与计划](docs/00-architecture.md)。

```powershell
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
.\build\minivllm_cli.exe "hello"
```

命令行输出 token ID 与十六进制字节；内置权重没有训练，输出不具语义。
逐步文档和对应 Git 标签见 `docs` 目录。
