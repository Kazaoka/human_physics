#pragma once

#include <fstream>
#include <mutex>
#include <string>
#include <string_view>

namespace human_sim {

enum class LogLevel {
    Debug = 0,
    Info = 1,
    Warning = 2,
    Error = 3
};

class Logger {
public:
    Logger() = default;
    ~Logger() = default;

    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    [[nodiscard]] bool openLogFile(const std::string& filePath, bool enableConsoleOutput = true);
    void setConsoleOutputEnabled(bool enabled);

    void log(LogLevel level, std::string_view category, std::string_view message);
    void debug(std::string_view category, std::string_view message);
    void info(std::string_view category, std::string_view message);
    void warning(std::string_view category, std::string_view message);
    void error(std::string_view category, std::string_view message);

    void logNumericalAnomaly(
        std::string_view componentName,
        std::string_view fieldName,
        double simulationTimeSeconds,
        std::string_view diagnosticDetail);

    [[nodiscard]] static std::string_view levelToString(LogLevel level) noexcept;

private:
    std::mutex mutex_;
    std::ofstream fileStream_;
    bool enableConsoleOutput_{true};
};

} // namespace human_sim
