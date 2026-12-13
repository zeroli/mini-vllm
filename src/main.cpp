#include "minivllm/engine.h"
#include <exception>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: minivllm_cli \"prompt\"\n";
        return 2;
    }
    try {
        minivllm::Engine engine(256, 4, 4, 8, 32);
        const auto id = engine.add(argv[1], 8);
        while (engine.has_work()) engine.step();
        const auto& result = engine.get(id);
        std::cout << "generated token ids:";
        for (int token : result.output) std::cout << ' ' << token;
        std::cout << "\noutput bytes (hex):";
        const auto bytes = minivllm::Tokenizer{}.decode(result.output);
        for (unsigned char byte : bytes) {
            std::cout << ' ' << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
