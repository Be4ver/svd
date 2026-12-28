#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace svd_cli {

// One stream per process. A job finishes its stream, releases temporary
// buffers and closes result files before the next request is acknowledged.
// Plan-only and malformed requests need no ACL initialization.
template<class Runtime> class Session {
    std::unique_ptr<Runtime> runtime_;
public:
    Runtime& Get(int device) {
        if (!runtime_) runtime_ = std::make_unique<Runtime>(device);
        if (runtime_->device != device)
            throw std::invalid_argument("all jobs in one session must use the same device");
        return *runtime_;
    }
};

// --jobs consumes one tab-separated argv per line. Arguments are passed
// directly to the ordinary parser. No shell parsing or command execution.
template<class Runtime, class Solve>
int Dispatch(int argc, char** argv, Solve solve) {
    Session<Runtime> session;
    if (argc != 2 || std::string(argv[1]) != "--jobs")
        return solve(argc, argv, session);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.find('\0') != std::string::npos) {
            std::cerr << "invalid NUL in job arguments\n";
            return 1;
        }
        std::vector<char*> args{argv[0], line.data()};
        for (char& ch : line) {
            if (ch == '\t') {
                ch = '\0';
                args.push_back(&ch + 1);
            }
        }
        const int count = static_cast<int>(args.size());
        args.push_back(nullptr);
        const int rc = solve(count, args.data(), session);
        std::cout << "\nSVD_RESULT\t" << rc << std::endl;
        // In particular, never reuse a stream after an ACL error.
        if (rc != 0) return rc;
        if (!std::cout) return 1;
    }
    return std::cin.eof() ? 0 : 1;
}

} // namespace svd_cli
